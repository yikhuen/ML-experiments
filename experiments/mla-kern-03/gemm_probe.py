"""Check whether weight layout / call form changes cuBLAS kernel choice for our GEMMs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from reference import get_init_inputs


def time_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def bench_gemm(label, M, K, N):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)  # nn.Linear layout
    wt = w.t().contiguous()  # [K, N] row-major
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    flops = 2 * M * K * N
    variants = {
        "F.linear(x, W)        [NT]": lambda: F.linear(a, w),
        "x @ W.t()             [NT]": lambda: a @ w.t(),
        "x @ Wt (contig [K,N]) [NN]": lambda: a @ wt,
        "mm(out=) NT": lambda: torch.mm(a, w.t(), out=out),
        "mm(out=) NN": lambda: torch.mm(a, wt, out=out),
    }
    print(f"\n  {label}: M={M} K={K} N={N}")
    for name, fn in variants.items():
        t = time_fn(fn)
        print(f"    {name:<28} {t*1000:8.1f} us  {flops/t/1e9:7.1f} TFLOP/s")


def main():
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, _ = get_init_inputs()
    B, S = 4, 2048
    m = B * S
    bench_gemm("gemm_a (fused qa+kva)", m, d_model, r_q + r_kv + d_rope)
    bench_gemm("gemm_q_b", m, r_q, H * (d_nope + d_rope))
    bench_gemm("gemm_kv_b", m, r_kv, H * (d_nope + d_v))
    bench_gemm("gemm_o", m, H * d_v, d_model)
    bench_gemm("gemm_a unfused: q_a", m, d_model, r_q)
    bench_gemm("gemm_a unfused: kv_a", m, d_model, r_kv + d_rope)


if __name__ == "__main__":
    main()
