"""Probe: dispatch-overhead floor, fast s_a transpose, and the minimal-launch scaled_mm path.

The harness times with cuda events recorded around the *python* call, so CPU
dispatch latency is fully counted. Minimising the number of torch ops per
forward matters as much as kernel efficiency at M=512.
"""
from __future__ import annotations

import glob
import os
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).parent))
import ref_impl  # noqa: E402


def bench_ms(fn, iters=50):
    for _ in range(15):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


# --------------------------------------------------------------------------- #
@triton.jit
def _transpose_sa(SRC, DST, M, KB: tl.constexpr, BM: tl.constexpr):
    """(M, KB) row-major  ->  (KB, M) row-major  (== (M,KB) column-major)."""
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    ck = tl.arange(0, KB)
    mask = rm < M
    x = tl.load(SRC + rm[:, None] * KB + ck[None, :], mask=mask[:, None], other=0.0)
    tl.store(DST + ck[:, None] * M + rm[None, :], tl.trans(x), mask=mask[None, :])


def sa_transpose_triton(sa, out=None):
    M, KB = sa.shape
    dst = torch.empty((KB, M), device=sa.device, dtype=sa.dtype) if out is None else out
    BM = 128
    _transpose_sa[(triton.cdiv(M, BM),)](sa, dst, M, KB=KB, BM=BM, num_warps=4)
    return dst


print("=" * 90)
print("PART 1: dispatch overhead floor (cuda-event timed, as the harness does)")
print("=" * 90)
x = torch.randn(4096, 32, device="cuda")
y = torch.empty(32, 4096, device="cuda")
small = torch.randn(32, 32, device="cuda")
cases = {
    "python no-op": lambda: None,
    "x.t() (view only)": lambda: x.t(),
    "torch.empty(4096,4096,bf16)": lambda: torch.empty(4096, 4096, device="cuda", dtype=torch.bfloat16),
    "x.t().contiguous()": lambda: x.t().contiguous(),
    "x.t().contiguous().t()": lambda: x.t().contiguous().t(),
    "small.t().contiguous().t()": lambda: small.t().contiguous().t(),
    "copy_ into preallocated": lambda: y.copy_(x.t()),
    "triton sa transpose": lambda: sa_transpose_triton(x),
    "triton sa transpose[pre-alloc]": lambda: sa_transpose_triton(x, out=y),
}
for name, fn in cases.items():
    print(f"  {name:34} {bench_ms(fn):8.4f} ms")

print()
print("=" * 90)
print("PART 2: minimal-launch scaled_mm path")
print("=" * 90)
SHAPES = [
    (512, 4096, 4096, 1),
    (2048, 4096, 4096, 2),
    (4096, 4096, 4096, 3),
    (1024, 7168, 4096, 4),
]
ref = ref_impl.Model().cuda().eval()
tot = {}
print(f"{'shape':>16} {'variant':>30} {'ms':>9} {'TFLOPS':>8} {'rel':>9} ok")
print("-" * 90)
with torch.no_grad():
    for M, N, K, seed in SHAPES:
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        out_ref = ref(a, sa, b, sb).float()
        flops = 2.0 * M * N * K
        bt = b.t()
        sb_view = sb.t()  # (KB, NB) stride (1, KB) -- already the required layout, ZERO copy
        sa_buf = torch.empty((K // 128, M), device=a.device, dtype=torch.float32)

        def v_triton_T():
            sat = sa_transpose_triton(sa, out=sa_buf)
            return torch._scaled_mm(a, bt, scale_a=sat.t(), scale_b=sb_view,
                                    out_dtype=torch.bfloat16)

        def v_torch_T():
            return torch._scaled_mm(a, bt, scale_a=sa.t().contiguous().t(), scale_b=sb_view,
                                    out_dtype=torch.bfloat16)

        def v_copy_T():
            sa_buf.copy_(sa.t())
            return torch._scaled_mm(a, bt, scale_a=sa_buf.t(), scale_b=sb_view,
                                    out_dtype=torch.bfloat16)

        sa_pre = sa.t().contiguous()

        def v_pre():
            return torch._scaled_mm(a, bt, scale_a=sa_pre.t(), scale_b=sb_view,
                                    out_dtype=torch.bfloat16)

        for name, fn in (
            ("sa:triton-T + sb:view", v_triton_T),
            ("sa:torch-T  + sb:view", v_torch_T),
            ("sa:copy_-T  + sb:view", v_copy_T),
            ("sa:PRE-T    + sb:view (floor)", v_pre),
        ):
            try:
                o = fn()
                rel = float(((o.float() - out_ref).norm() / out_ref.norm()).item())
                cos = float(torch.nn.functional.cosine_similarity(
                    o.float().flatten(), out_ref.flatten(), dim=0).item())
                ok = bool(torch.isfinite(o).all().item() and rel <= 0.015 and cos >= 0.9998)
                ms = bench_ms(fn)
                tot.setdefault(name, 0.0)
                tot[name] += ms
                print(f"{f'{M}x{N}x{K}':>16} {name:>30} {ms:9.4f} {flops / (ms * 1e9):8.1f} "
                      f"{rel:9.5f} {'OK' if ok else 'BAD'}")
            except Exception as ex:
                tot[name] = float("inf")
                print(f"{f'{M}x{N}x{K}':>16} {name:>30}   ERR {type(ex).__name__}: "
                      f"{str(ex).replace(chr(10), ' ')[:50]}")
        del a, sa, b, sb, out_ref, bt
        torch.cuda.empty_cache()

print("\n--- totals (ms over 4 shapes), ref = 1.519 ms ---")
for k, v in sorted(tot.items(), key=lambda kv: kv[1]):
    print(f"  {k:>30} {v:9.4f}   speedup {1.519 / v:5.2f}x")

print()
print("=" * 90)
print("PART 3: cu13 wheel contents (nvcc? cublasLt lib?)")
print("=" * 90)
for pat in (
    "/usr/local/lib/python3.11/site-packages/nvidia/cu13/bin/*",
    "/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib/libcublas*",
    "/usr/local/lib/python3.11/site-packages/torch/lib/libcublas*",
):
    print(f"  {pat}")
    for p in sorted(glob.glob(pat))[:25]:
        print("    ", os.path.basename(p))
