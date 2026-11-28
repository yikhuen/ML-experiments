"""Probe the remote H100 toolchain: torch/triton versions and available FP8 blockwise GEMM paths."""
from __future__ import annotations

import subprocess
import sys

import torch

print("python", sys.version.replace("\n", " "))
print("torch", torch.__version__, "cuda", torch.version.cuda)
try:
    import triton

    print("triton", triton.__version__)
except Exception as e:  # pragma: no cover
    print("triton import failed:", e)

print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
props = torch.cuda.get_device_properties(0)
print(
    "SMs", props.multi_processor_count,
    "mem_GB", round(props.total_memory / 1e9, 1),
    "smem_per_sm", getattr(props, "shared_memory_per_multiprocessor", "?"),
)

print("--- nvcc ---")
for cmd in (["nvcc", "--version"], ["ptxas", "--version"]):
    try:
        print(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip())
    except Exception as e:
        print(cmd[0], "failed:", e)

print("--- _scaled_mm blockwise probe ---")
M = N = K = 1024
a = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
b = torch.randn(N, K, device="cuda").to(torch.float8_e4m3fn)

variants = {
    "per_tensor": (torch.ones((), device="cuda"), torch.ones((), device="cuda")),
    "rowwise": (torch.ones(M, 1, device="cuda"), torch.ones(1, N, device="cuda")),
    "blockwise_1x128_128x128": (
        torch.ones(M, K // 128, device="cuda"),
        torch.ones(N // 128, K // 128, device="cuda"),
    ),
    "blockwise_1x128_128x128_T": (
        torch.ones(K // 128, M, device="cuda").t(),
        torch.ones(K // 128, N // 128, device="cuda").t(),
    ),
}
for name, (sa, sb) in variants.items():
    try:
        out = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        print(f"  {name}: OK {tuple(out.shape)} {out.dtype} finite={bool(torch.isfinite(out).all())}")
    except Exception as e:
        print(f"  {name}: FAIL {type(e).__name__}: {str(e)[:300]}")

print("--- optional libs ---")
for mod in ("deep_gemm", "fbgemm_gpu", "flashinfer", "cutlass", "nvidia.cutlass_dsl"):
    try:
        __import__(mod)
        print("  ", mod, "available")
    except Exception as e:
        print("  ", mod, "no:", type(e).__name__)
