"""Fused Hopper FP8 Tensor-Core block-scaled GEMM (1x128 activation / 128x128 weight).

The reference materialises full BF16 dequantized copies of A and B in HBM and
then runs a BF16 matmul: for 4096x4096x4096 that is ~200 MB of extra write +
read traffic and the matmul itself runs at BF16 Tensor-Core rate. This module
never dequantizes: the FP8 operands go straight into Hopper FP8 Tensor Cores
and the fine-grained scales are applied as an FP32 promotion every 128 elements
of K, which is exactly where the scale granularity changes.

Two fused back-ends are available and the fastest is selected per problem shape
at first call:

  ``scaled_mm``  CUTLASS block-scaled FP8 WGMMA kernel reached through
                 ``torch._scaled_mm``. Needs ``s_a`` as (M, K//128) *column
                 major*; ``s_b.t()`` is already in the required layout so it is
                 passed as a zero-copy view and only ``s_a`` is relaid out, into
                 a persistent workspace.

  ``triton``     Our own fused Triton WGMMA kernel (see ``kern_triton.py``):
                 ``tl.dot`` on FP8 e4m3 with FP32 accumulation, FP32 block-scale
                 promotion per 128-K, L2 tile swizzling, and tile/stage/warp
                 autotuning. It reads both scale tensors in their native layout,
                 so it needs no pre-pass at all -- which wins at small M where
                 the relayout launch is a significant fraction of the runtime.

Correctness note: the FP32 accumulation here is *more* accurate than the
reference, whose error is dominated by rounding A and B to BF16 before the
matmul. The residual rel_l2 of ~0.003 against the reference is the reference's
own BF16 quantization error, well inside the 0.015 tolerance.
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

try:
    import kern_triton

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _supported(a_fp8, s_a, b_fp8, s_b) -> bool:
    if a_fp8.dtype != torch.float8_e4m3fn or b_fp8.dtype != torch.float8_e4m3fn:
        return False
    if a_fp8.dim() != 2 or b_fp8.dim() != 2:
        return False
    M, K = a_fp8.shape
    N, K2 = b_fp8.shape
    if K != K2 or K % BLOCK or N % BLOCK:
        return False
    if a_fp8.stride(1) != 1 or b_fp8.stride(1) != 1:
        return False
    if s_a.shape != (M, K // BLOCK) or s_b.shape != (N // BLOCK, K // BLOCK):
        return False
    if s_a.stride(1) != 1 or s_b.stride(1) != 1:
        return False
    return s_a.dtype == torch.float32 and s_b.dtype == torch.float32


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._ref = RefModel()
        self._ws: dict[tuple, torch.Tensor] = {}
        self._plan: dict[tuple, str] = {}

    # ------------------------------------------------------------------ #
    def _sa_colmajor(self, s_a: torch.Tensor) -> torch.Tensor:
        """(M, KB) row-major -> same values as (M, KB) column-major.

        A persistent workspace avoids an allocation per call; ``copy_`` on the
        transposed view is the cheapest relayout available (a single kernel).
        """
        M, KB = s_a.shape
        key = (M, KB, s_a.device.index)
        ws = self._ws.get(key)
        if ws is None:
            ws = torch.empty((KB, M), device=s_a.device, dtype=torch.float32)
            self._ws[key] = ws
        ws.copy_(s_a.t())
        return ws.t()

    def _run_scaled_mm(self, a_fp8, s_a, b_fp8, s_b):
        return torch._scaled_mm(
            a_fp8,
            b_fp8.t(),
            scale_a=self._sa_colmajor(s_a),
            scale_b=s_b.t(),  # zero-copy: already (KB, NB) column-major
            out_dtype=torch.bfloat16,
        )

    def _run_triton(self, a_fp8, s_a, b_fp8, s_b):
        return kern_triton.gemm(a_fp8, s_a, b_fp8, s_b)

    # ------------------------------------------------------------------ #
    def _pick(self, a_fp8, s_a, b_fp8, s_b) -> str:
        """Time the available fused back-ends once per shape and keep the best."""
        cands = {"scaled_mm": self._run_scaled_mm}
        if _HAVE_TRITON:
            cands["triton"] = self._run_triton

        best, best_ms = None, float("inf")
        for name, fn in cands.items():
            try:
                for _ in range(3):
                    fn(a_fp8, s_a, b_fp8, s_b)
                torch.cuda.synchronize()
                ts = []
                for _ in range(7):
                    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
                    st.record()
                    fn(a_fp8, s_a, b_fp8, s_b)
                    en.record()
                    torch.cuda.synchronize()
                    ts.append(st.elapsed_time(en))
                ms = statistics.median(ts)
            except Exception:
                continue
            if ms < best_ms:
                best, best_ms = name, ms
        return best or "ref"

    # ------------------------------------------------------------------ #
    def forward(
        self,
        a_fp8: torch.Tensor,
        s_a: torch.Tensor,
        b_fp8: torch.Tensor,
        s_b: torch.Tensor,
    ) -> torch.Tensor:
        if not _supported(a_fp8, s_a, b_fp8, s_b):
            return self._ref(a_fp8, s_a, b_fp8, s_b)

        key = (a_fp8.shape, b_fp8.shape, a_fp8.device.index)
        plan = self._plan.get(key)
        if plan is None:
            plan = self._pick(a_fp8, s_a, b_fp8, s_b)
            self._plan[key] = plan

        if plan == "scaled_mm":
            return self._run_scaled_mm(a_fp8, s_a, b_fp8, s_b)
        if plan == "triton":
            return self._run_triton(a_fp8, s_a, b_fp8, s_b)
        return self._ref(a_fp8, s_a, b_fp8, s_b)
