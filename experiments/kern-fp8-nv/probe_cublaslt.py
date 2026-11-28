"""Probe: cuBLASLt 13.2 block-scaled FP8 availability + precise triton launch overhead."""
from __future__ import annotations

import glob
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

CU13 = "/usr/local/lib/python3.11/site-packages/nvidia/cu13"

print("=" * 90)
print("PART 1: cu13 wheel layout")
print("=" * 90)
for sub in ("include", "lib", "bin"):
    d = os.path.join(CU13, sub)
    files = sorted(os.listdir(d)) if os.path.isdir(d) else []
    print(f"  {sub}/ ({len(files)} entries):")
    print("    ", ", ".join(files[:40]))
print("  other nvidia/* packages:")
print("    ", ", ".join(sorted(os.listdir("/usr/local/lib/python3.11/site-packages/nvidia"))))

hdr = os.path.join(CU13, "include", "cublasLt.h")
print()
print("=" * 90)
print("PART 2: cublasLt scale-mode enums + doc comments")
print("=" * 90)
if os.path.exists(hdr):
    txt = Path(hdr).read_text(errors="ignore")
    m = re.search(r"typedef enum\s*\{[^}]*?cublasLtMatmulMatrixScale_t", txt, re.S)
    if m:
        print(m.group(0)[:4000])
    else:
        # fall back: print every line mentioning SCALE_MODE / MatrixScale
        for i, line in enumerate(txt.splitlines()):
            if ("MATRIX_SCALE" in line or "MatrixScale" in line or "SCALE_MODE" in line
                    or "BLK128x128" in line or "OUTER_VEC" in line or "VEC128" in line):
                print(f"  {i}: {line.strip()[:150]}")
else:
    print("  missing", hdr)

print()
print("=" * 90)
print("PART 3: does torch already link libcublasLt.so.13 ? can g++ see the headers?")
print("=" * 90)
print("  maps:")
try:
    maps = Path("/proc/self/maps").read_text()
    for lib in sorted({os.path.basename(x) for x in re.findall(r"\S*libcublas\S*", maps)}):
        print("    ", lib)
except Exception as e:
    print("   ", e)
src = """
#include <cublasLt.h>
#include <cstdio>
int main(){ printf("CUBLAS_VER %d.%d\\n", CUBLAS_VER_MAJOR, CUBLAS_VER_MINOR);
#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
  printf("macro OUTER_VEC\\n");
#endif
  printf("enum outer_vec=%d blk128=%d vec128=%d\\n",
    (int)CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
    (int)CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F,
    (int)CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F);
  return 0; }
"""
Path("/tmp/t.cpp").write_text(src)
inc = os.path.join(CU13, "include")
r = subprocess.run(
    ["g++", "/tmp/t.cpp", "-I", inc, "-o", "/tmp/t",
     "-L", os.path.join(CU13, "lib"), "-lcublasLt", "-lcudart"],
    capture_output=True, text=True,
)
print("  compile rc:", r.returncode)
if r.returncode:
    print("  stderr:", r.stderr[:1500])
else:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(CU13, "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    r2 = subprocess.run(["/tmp/t"], capture_output=True, text=True, env=env)
    print("  run:", r2.stdout.strip(), r2.stderr[:300])

print()
print("=" * 90)
print("PART 4: precise triton launch overhead")
print("=" * 90)


@triton.jit
def _nop(X):
    tl.store(X + tl.program_id(0), 1.0)


@triton.jit
def _nop2(X, N: tl.constexpr):
    tl.store(X + tl.program_id(0), 1.0)


x = torch.zeros(1024, device="cuda")


def bench_ms(fn, iters=60):
    for _ in range(20):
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


_nop[(1,)](x)
_nop2[(1,)](x, N=4)
compiled = _nop.device_caches[torch.cuda.current_device()][0] if hasattr(_nop, "device_caches") else None
cases = {
    "python no-op": lambda: None,
    "torch.add scalar": lambda: x.add_(1.0),
    "triton _nop[(1,)]": lambda: _nop[(1,)](x),
    "triton _nop2 (constexpr kwarg)": lambda: _nop2[(1,)](x, N=4),
    "triton _nop[grid-lambda]": lambda: _nop[lambda m: (1,)](x),
}
for name, fn in cases.items():
    print(f"  {name:34} {bench_ms(fn):8.4f} ms")

# raw CompiledKernel launch, bypassing JITFunction.run
try:
    key = list(_nop.cache[torch.cuda.current_device()].keys())[0] if hasattr(_nop, "cache") else None
    print("  jit cache keys:", str(key)[:80] if key else "n/a")
except Exception as e:
    print("  cache introspect:", e)

print()
print("=" * 90)
print("PART 5: nvcc 12.4 vs torch cu13 -- can cpp_extension build a .cu at all?")
print("=" * 90)
print("  torch.utils.cpp_extension.CUDA_HOME:", end=" ")
try:
    from torch.utils.cpp_extension import CUDA_HOME

    print(CUDA_HOME)
except Exception as e:
    print(e)
print("  cudart in cu13:", [os.path.basename(p) for p in glob.glob(os.path.join(CU13, "lib", "libcudart*"))])
print("  torch/lib cuda libs:",
      [os.path.basename(p) for p in sorted(glob.glob("/usr/local/lib/python3.11/site-packages/torch/lib/lib*cu*"))][:20])
