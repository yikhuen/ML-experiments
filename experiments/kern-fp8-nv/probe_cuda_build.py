"""Can we build real Hopper device code here? nvcc is 12.4 but torch is cu13.2.

Route A: torch cpp_extension with a .cu source (nvcc 12.4 host+device, links
         against torch's cu13 libs -> two cudart majors in one process).
Route B: nvcc -cubin only (no host code), loaded through the version-stable
         CUDA *driver* API from a host-only extension.
Also checks that ptxas 12.4 accepts sm_90a wgmma.m64nNk32 FP8 asm and TMA.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import torch

print("torch", torch.__version__, "| nvcc:", end=" ")
print(subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
      .stdout.strip().splitlines()[-1])

# --------------------------------------------------------------------------- #
WGMMA_CU = r"""
#include <cuda_fp8.h>
#include <cstdint>

// Hopper FP8 e4m3 WGMMA: D(f32) += A(e4m3) * B(e4m3), 64x128x32 per instruction
__device__ __forceinline__ void wgmma_m64n128k32_f32_e4m3(
    float d[64], uint64_t desc_a, uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      " %32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      " %48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      " %64, %65, %66, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
        "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "n"(1));
}

__global__ void smoke(float* out, const __nv_fp8_e4m3* a) {
  __shared__ __align__(128) __nv_fp8_e4m3 buf[128 * 32];
  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;
  if (threadIdx.x < 128) buf[threadIdx.x] = a[threadIdx.x];
  __syncthreads();
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  uint64_t da = 0, db = 0;
  wgmma_m64n128k32_f32_e4m3(d, da, db, 1);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  if (threadIdx.x == 0) out[0] = d[0] + (float)buf[0];
}

// TMA / cp.async.bulk.tensor smoke
__global__ void tma_smoke(const __grid_constant__ CUtensorMap desc, float* out) {
  out[0] = 1.f;
}
"""

TRIVIAL_CU = r"""
#include <torch/extension.h>
__global__ void addk(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += 1.0f;
}
void add_one(torch::Tensor t) {
  int n = t.numel();
  addk<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      t.data_ptr<float>(), n);
}
"""

print()
print("=" * 86)
print("STEP 1: does ptxas 12.4 accept sm_90a FP8 wgmma + CUtensorMap? (-cubin only)")
print("=" * 86)
d = tempfile.mkdtemp()
cu = os.path.join(d, "w.cu")
with open(cu, "w") as f:
    f.write("#include <cuda.h>\n" + WGMMA_CU)
r = subprocess.run(
    ["nvcc", "-arch=sm_90a", "-cubin", "-o", os.path.join(d, "w.cubin"), cu,
     "-I", "/usr/local/cuda/include"],
    capture_output=True, text=True,
)
print("  rc:", r.returncode)
if r.returncode:
    print("  stderr:", r.stderr[:2000])
else:
    sz = os.path.getsize(os.path.join(d, "w.cubin"))
    print(f"  OK, cubin {sz} bytes -- Hopper FP8 wgmma asm assembles with nvcc 12.4")

print()
print("=" * 86)
print("STEP 2: torch cpp_extension with a .cu source (nvcc 12.4 + torch cu13 libs)")
print("=" * 86)
try:
    from torch.utils.cpp_extension import load_inline

    m = load_inline(
        name="probe_cu",
        cpp_sources="#include <torch/extension.h>\nvoid add_one(torch::Tensor);\n"
                    "PYBIND11_MODULE(TORCH_EXTENSION_NAME, mm){ mm.def(\"add_one\", &add_one); }",
        cuda_sources=TRIVIAL_CU.replace("#include <torch/extension.h>",
                                        "#include <torch/extension.h>\n"
                                        "#include <c10/cuda/CUDAStream.h>"),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-arch=sm_90a"],
        verbose=False,
    )
    t = torch.zeros(1024, device="cuda")
    m.add_one(t)
    torch.cuda.synchronize()
    ok = bool((t == 1.0).all().item())
    print("  BUILD OK, kernel ran, result correct:", ok)
except Exception as e:
    print("  FAILED:", type(e).__name__, str(e)[:900])

print()
print("=" * 86)
print("STEP 3: pip / network availability (for CUTLASS headers)")
print("=" * 86)
r = subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", d,
                    "nvidia-cutlass"], capture_output=True, text=True, timeout=180)
print("  pip download nvidia-cutlass rc:", r.returncode)
print("  ", (r.stdout + r.stderr).strip().replace("\n", " | ")[:500])
