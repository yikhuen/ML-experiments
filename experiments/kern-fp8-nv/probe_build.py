"""Find C++ flags that let a host-only torch extension compile on this image."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import torch

CU13 = "/usr/local/lib/python3.11/site-packages/nvidia/cu13"
TORCH_DIR = os.path.dirname(torch.__file__)

print("torch", torch.__version__, "| CXX11_ABI", torch._C._GLIBCXX_USE_CXX11_ABI)
print("g++ version:", subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0])

SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
torch::Tensor f(torch::Tensor a) {
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  (void)s;
  cublasLtHandle_t h = nullptr;
  (void)cublasLtCreate(&h);
  return a;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("f", &f); }
"""

incs = [
    f"{TORCH_DIR}/include",
    f"{TORCH_DIR}/include/torch/csrc/api/include",
    f"{CU13}/include",
    "/usr/local/cuda/include",
    f"/usr/include/python3.11",
    os.path.join(os.path.dirname(os.__file__), "..", "..", "include", "python3.11"),
]
import sysconfig

incs.append(sysconfig.get_paths()["include"])

os.makedirs("/tmp/bt", exist_ok=True)
with open("/tmp/bt/m.cpp", "w") as f:
    f.write(SRC)

abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
for std in ("c++17", "c++20", "gnu++17", "gnu++20"):
    cmd = ["g++", "-c", "/tmp/bt/m.cpp", "-o", "/tmp/bt/m.o", "-O1", f"-std={std}",
           f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-DTORCH_EXTENSION_NAME=probe",
           "-DTORCH_API_INCLUDE_EXTENSION_H", "-fPIC"]
    for i in incs:
        cmd += ["-I", i]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok = r.returncode == 0
    print(f"\n=== std={std}: {'OK' if ok else 'FAIL'}")
    if not ok:
        errs = [ln for ln in r.stderr.splitlines() if " error:" in ln]
        for ln in errs[:6]:
            print("   ", ln[:200])
        if not errs:
            print("   ", r.stderr[:600])
    else:
        print("    compiled cleanly")
        break
