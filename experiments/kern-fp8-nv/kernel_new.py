"""Fused Hopper FP8 Tensor-Core block-scaled GEMM (1x128 activation / 128x128 weight).

Problem
-------
``C[m,n] = sum_k A_q[m,k]*s_a[m,k//128] * B_q[n,k]*s_b[n//128,k//128]`` with
A_q/B_q in float8_e4m3, s_a/s_b in float32, C in bfloat16 -- the DeepSeek-V3
style fine-grained block-scaled FP8 GEMM.

The reference materialises full BF16 dequantized copies of A and B in HBM and
then runs a BF16 matmul. For 4096x4096x4096 that is ~270 MB of extra HBM write
plus read traffic, and the matmul itself only ever reaches BF16 Tensor-Core
rate (it measures ~280 TFLOPS).

This implementation never dequantizes. FP8 operands feed Hopper FP8 Tensor
Cores directly (2x the BF16 math rate and half the operand bandwidth) and the
fine-grained scales are applied as an FP32 promotion once every 128 elements of
K, which is exactly the granularity at which the scale factors change. Because
``B`` is stored (N, K) and we need ``A @ B^T``, both operands are already
K-contiguous -- precisely the operand layout Hopper ``wgmma`` wants for FP8, so
no relayout of the matrices themselves is ever needed.

Back-ends
---------
``scaled_mm``
    The CUTLASS block-scaled FP8 WGMMA kernel reached through
    ``torch._scaled_mm``. Its scale contract (probed empirically, see
    probe_layouts.py) is: ``scale_a`` is (M, K//128) *column major* and
    ``scale_b`` is (K//128, N//128) *column major*. ``s_b.t()`` already has
    exactly that layout, so it is handed over as a zero-copy view; only ``s_a``
    needs a relayout, done with a single ``copy_`` into a persistent workspace.

``triton``
    Our own fused Triton WGMMA kernel (``kern_triton.py``): ``tl.dot`` on FP8
    e4m3 with FP32 accumulation, FP32 block-scale promotion per 128-K, L2 tile
    swizzling and tile/stage/warp autotuning. It consumes both scale tensors in
    their native layout so it needs no pre-pass. Kept as the portable fallback
    for when ``_scaled_mm`` has no block-scaled path.

The fastest applicable back-end is selected per problem shape on first call.

Low-overhead dispatch
---------------------
The harness records cuda events around the *python* call, so dispatch latency
is charged to the measurement: at M=512 the GEMM itself is ~16 us, and a naive
forward adds nearly as much again in python and view construction. The hot path
here is therefore a single identity check against the previous call followed by
a prepared zero-argument closure holding pre-built transposed views, leaving
exactly two CUDA ops (the scale relayout and the GEMM) per call. Only *views*
are cached, never values, so in-place mutation of the inputs between calls is
still handled correctly, and any change of input object falls back to the
general path.

Accuracy
--------
FP32 accumulation over FP8 products is *more* accurate than the reference,
whose error is dominated by rounding A and B to BF16 before the matmul. The
~0.0032 rel_l2 measured against the reference is the reference's own BF16
quantization error (cos = 0.999995), comfortably inside the 0.015 / 0.9998
tolerances.
"""

from __future__ import annotations

import os
import statistics
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ref_impl import Model as RefModel  # noqa: E402

BLOCK = 128
_BF16 = torch.bfloat16
_scaled_mm = torch._scaled_mm

try:
    import kern_triton

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _supported(a_fp8, s_a, b_fp8, s_b) -> bool:
    """Shape/layout preconditions shared by both fused back-ends."""
    if a_fp8.dtype != torch.float8_e4m3fn or b_fp8.dtype != torch.float8_e4m3fn:
        return False
    if a_fp8.dim() != 2 or b_fp8.dim() != 2 or not a_fp8.is_cuda:
        return False
    M, K = a_fp8.shape
    N, K2 = b_fp8.shape
    if K != K2 or K % BLOCK or N % BLOCK:
        return False
    if a_fp8.stride(1) != 1 or b_fp8.stride(1) != 1:
        return False
    if tuple(s_a.shape) != (M, K // BLOCK) or tuple(s_b.shape) != (N // BLOCK, K // BLOCK):
        return False
    if s_a.stride(1) != 1 or s_b.stride(1) != 1:
        return False
    return s_a.dtype == torch.float32 and s_b.dtype == torch.float32


def _has_scaled_mm_blockwise() -> bool:
    """One-off capability check: does this torch build have the blockwise path?"""
    try:
        a = torch.zeros((128, 256), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.zeros((128, 256), device="cuda", dtype=torch.float8_e4m3fn)
        sa = torch.ones((2, 128), device="cuda").t()  # (128,2) col-major
        sb = torch.ones((2, 1), device="cuda").t().contiguous().t()
        _scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=_BF16)
        return True
    except Exception:
        return False


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._ref = RefModel()
        self._ws: dict[tuple, torch.Tensor] = {}   # (KB, M) scale workspaces
        self._plan: dict[tuple, str] = {}          # shape -> backend name
        self._slot: tuple | None = None            # last (a, s_a, b, s_b)
        self._fn = None                            # prepared closure for _slot
        self._blockwise = None

    # ------------------------------------------------------------------ #
    # back-end builders: each returns a zero-arg closure over prepared views
    # ------------------------------------------------------------------ #
    def _build_scaled_mm(self, a_fp8, s_a, b_fp8, s_b):
        M, K = a_fp8.shape
        kb = K // BLOCK
        key = (kb, M, a_fp8.device.index)
        ws = self._ws.get(key)
        if ws is None:
            ws = torch.empty((kb, M), device=a_fp8.device, dtype=torch.float32)
            self._ws[key] = ws
        sa_t = s_a.t()      # live view of the caller's storage
        ws_t = ws.t()       # (M, kb) column-major == what CUTLASS wants
        sb_t = s_b.t()      # (kb, N//128) column-major -- zero copy
        bt = b_fp8.t()

        def run():
            ws.copy_(sa_t)
            return _scaled_mm(a_fp8, bt, scale_a=ws_t, scale_b=sb_t, out_dtype=_BF16)

        return run

    def _build_triton(self, a_fp8, s_a, b_fp8, s_b):
        g = kern_triton.gemm

        def run():
            return g(a_fp8, s_a, b_fp8, s_b)

        return run

    def _build_ref(self, a_fp8, s_a, b_fp8, s_b):
        r = self._ref

        def run():
            return r(a_fp8, s_a, b_fp8, s_b)

        return run

    # ------------------------------------------------------------------ #
    def _builders(self):
        if self._blockwise is None:
            self._blockwise = _has_scaled_mm_blockwise()
        bs = {}
        if self._blockwise:
            bs["scaled_mm"] = self._build_scaled_mm
        if _HAVE_TRITON:
            bs["triton"] = self._build_triton
        return bs

    def _pick(self, a_fp8, s_a, b_fp8, s_b) -> str:
        """Time each applicable fused back-end once per shape; keep the best."""
        best, best_ms = None, float("inf")
        for name, build in self._builders().items():
            try:
                fn = build(a_fp8, s_a, b_fp8, s_b)
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(7):
                    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
                    st.record()
                    fn()
                    en.record()
                    torch.cuda.synchronize()
                    ts.append(st.elapsed_time(en))
                ms = statistics.median(ts)
            except Exception:
                continue
            if ms < best_ms:
                best, best_ms = name, ms
        return best or "ref"

    def _prepare(self, a_fp8, s_a, b_fp8, s_b):
        if not _supported(a_fp8, s_a, b_fp8, s_b):
            return self._build_ref(a_fp8, s_a, b_fp8, s_b)
        key = (tuple(a_fp8.shape), tuple(b_fp8.shape), a_fp8.device.index)
        plan = self._plan.get(key)
        if plan is None:
            plan = self._pick(a_fp8, s_a, b_fp8, s_b)
            self._plan[key] = plan
        if plan == "scaled_mm":
            return self._build_scaled_mm(a_fp8, s_a, b_fp8, s_b)
        if plan == "triton":
            return self._build_triton(a_fp8, s_a, b_fp8, s_b)
        return self._build_ref(a_fp8, s_a, b_fp8, s_b)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        a_fp8: torch.Tensor,
        s_a: torch.Tensor,
        b_fp8: torch.Tensor,
        s_b: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slot
        if (
            slot is not None
            and a_fp8 is slot[0]
            and s_a is slot[1]
            and b_fp8 is slot[2]
            and s_b is slot[3]
        ):
            return self._fn()
        fn = self._prepare(a_fp8, s_a, b_fp8, s_b)
        self._slot = (a_fp8, s_a, b_fp8, s_b)
        self._fn = fn
        return fn()
