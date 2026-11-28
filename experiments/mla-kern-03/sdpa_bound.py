"""Bracket the achievable attention performance with PyTorch's tuned backends.

Our shape (d_qk=192, d_v=128, causal, B=4 H=16 S=2048) is not natively served by
the fused SDPA backends, so we time the two square shapes that bracket it and
report the implied TFLOP/s ceiling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def time_fn(fn, warmup=5, iters=30):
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


def main():
    B, H, S = 4, 16, 2048
    print(f"{'backend':<10} {'d_qk':>5} {'d_v':>5} {'us':>9} {'TFLOP/s':>9}")
    for d_qk, d_v in [(128, 128), (192, 128), (192, 192), (256, 256)]:
        q = torch.randn(B, H, S, d_qk, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, d_qk, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, d_v, device="cuda", dtype=torch.bfloat16)
        flops = B * H * S * S * 0.5 * 2 * (d_qk + d_v)
        for name, backend in [
            ("flash", SDPBackend.FLASH_ATTENTION),
            ("cudnn", SDPBackend.CUDNN_ATTENTION),
            ("mem_eff", SDPBackend.EFFICIENT_ATTENTION),
        ]:
            try:
                with sdpa_kernel(backend):
                    fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    fn()
                    t = time_fn(fn)
                print(f"{name:<10} {d_qk:>5} {d_v:>5} {t*1000:9.1f} {flops/t/1e9:9.1f}")
            except Exception as exc:
                print(f"{name:<10} {d_qk:>5} {d_v:>5}   unsupported ({type(exc).__name__})")

    # Pure GEMM roofline for the two attention matmuls at these shapes.
    print("\n== bf16 GEMM roofline (square, large) ==")
    for n in [4096, 8192]:
        a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        t = time_fn(lambda: a @ b)
        print(f"  {n}^3 matmul: {t*1000:8.1f} us  {2*n**3/t/1e9:7.1f} TFLOP/s")


if __name__ == "__main__":
    main()
