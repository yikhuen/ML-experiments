"""Block-scaled FP8 GEMM via a host-only C++ extension (no nvcc / device code needed).

Two routes live here:

1. ``lt_gemm`` -- direct ``cublasLtMatmul`` with CUDA 13.2's native fine-grained
   FP8 block-scale modes::

     CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F   (3)  1x128 along K, per row
     CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F      (4)
     CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F  (5)  128x128 blocks

   Column-major mapping for ``C_rm(M,N) = A_rm(M,K) @ B_rm(N,K)^T``::

     C_cm(N,M) = B_cm(K,N)^T @ A_cm(K,M)
       cublas "A" := our B (weight, 128x128 scales), transa=T, ld=K
       cublas "B" := our A (activation, 1x128 scales), transb=N, ld=K
       cublas "D" := C seen as (N,M) col-major, ld=N

2. ``fused_scaled_mm`` -- one Python call that transposes ``s_a`` into the
   layout the CUTLASS block-scaled kernel requires *and* runs the GEMM, so the
   benchmark pays python/dispatch latency once instead of twice. ``s_b`` needs
   no copy at all: ``s_b.t()`` already has the required (KB,NB) column-major
   layout.

libcublasLt.so.13 is already resident in the torch process; we only need the
cu13 headers at compile time, and the translation unit is pure host code.
"""

from __future__ import annotations

import os
import sys

import torch

_CU13 = "/usr/local/lib/python3.11/site-packages/nvidia/cu13"

_CPP = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#define LT_CHECK(expr)                                                         \
  do {                                                                         \
    cublasStatus_t st__ = (expr);                                              \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
      throw std::runtime_error(std::string("cublasLt error ") +                \
                               std::to_string((int)st__) + " at " + #expr);    \
    }                                                                          \
  } while (0)

namespace {

cublasLtHandle_t g_handle = nullptr;
void* g_ws = nullptr;
size_t g_ws_bytes = 0;
std::mutex g_mu;

struct PlanKey {
  int64_t m, n, k;
  int sa_mode, sb_mode, fast_accum, dtype;
  bool operator<(const PlanKey& o) const {
    return std::tie(m, n, k, sa_mode, sb_mode, fast_accum, dtype) <
           std::tie(o.m, o.n, o.k, o.sa_mode, o.sb_mode, o.fast_accum, o.dtype);
  }
};
struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool have_algo = false;
  size_t ws = 0;
  int heur_status = -1;
  int n_results = 0;
};
std::map<PlanKey, Plan> g_plans;

void ensure_handle() {
  if (!g_handle) {
    LT_CHECK(cublasLtCreate(&g_handle));
    g_ws_bytes = 64ull << 20;
    if (cudaMalloc(&g_ws, g_ws_bytes) != cudaSuccess) {
      g_ws = nullptr;
      g_ws_bytes = 0;
    }
  }
}

Plan& get_plan(int64_t M, int64_t N, int64_t K, int sa_mode, int sb_mode,
               int fast_accum, int dtype) {
  PlanKey key{M, N, K, sa_mode, sb_mode, fast_accum, dtype};
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second;

  Plan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));

  if (sa_mode >= 0) {
    cublasLtMatmulMatrixScale_t am = (cublasLtMatmulMatrixScale_t)sa_mode;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                            &am, sizeof(am)));
  }
  if (sb_mode >= 0) {
    cublasLtMatmulMatrixScale_t bm = (cublasLtMatmulMatrixScale_t)sb_mode;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                            &bm, sizeof(bm)));
  }
  if (fast_accum) {
    int8_t fa = 1;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                            &fa, sizeof(fa)));
  }

  cudaDataType_t dt = (dtype == 0) ? CUDA_R_16BF : ((dtype == 1) ? CUDA_R_16F : CUDA_R_32F);
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_8F_E4M3, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_8F_E4M3, K, M, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.lc, dt, N, M, N));

  cublasLtMatmulPreference_t pref = nullptr;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_bytes, sizeof(g_ws_bytes)));
  cublasLtMatmulHeuristicResult_t res[16];
  int got = 0;
  cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
      g_handle, p.op, p.la, p.lb, p.lc, p.lc, pref, 16, res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  p.heur_status = (int)hst;
  p.n_results = got;
  if (hst == CUBLAS_STATUS_SUCCESS && got > 0) {
    p.algo = res[0].algo;
    p.have_algo = true;
    p.ws = res[0].workspaceSize;
  }
  return g_plans.emplace(key, p).first->second;
}

}  // namespace

// returns (heuristic_status, n_results)
std::vector<int64_t> lt_probe(int64_t M, int64_t N, int64_t K, int64_t sa_mode,
                              int64_t sb_mode, int64_t fast_accum, int64_t dtype) {
  std::lock_guard<std::mutex> lk(g_mu);
  ensure_handle();
  try {
    Plan& p = get_plan(M, N, K, (int)sa_mode, (int)sb_mode, (int)fast_accum, (int)dtype);
    return {(int64_t)p.heur_status, (int64_t)p.n_results};
  } catch (const std::exception& e) {
    return {-99, 0};
  }
}

torch::Tensor lt_gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b,
                      torch::Tensor sb, int64_t sa_mode, int64_t sb_mode,
                      int64_t fast_accum, c10::optional<torch::Tensor> out) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be cuda");
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn, "a must be e4m3");
  TORCH_CHECK(b.scalar_type() == at::kFloat8_e4m3fn, "b must be e4m3");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1, "need K-contiguous operands");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "K mismatch");

  at::cuda::CUDAGuard guard(a.device());
  torch::Tensor c = out.has_value()
                        ? *out
                        : torch::empty({M, N}, a.options().dtype(torch::kBFloat16));

  std::lock_guard<std::mutex> lk(g_mu);
  ensure_handle();
  Plan& p = get_plan(M, N, K, (int)sa_mode, (int)sb_mode, (int)fast_accum, 0);
  TORCH_CHECK(p.have_algo, "cublasLt: no algorithm (heuristic status ",
              p.heur_status, ", results ", p.n_results, ")");

  const void* sa_ptr = sa.data_ptr();
  const void* sb_ptr = sb.data_ptr();
  // cublas A == our B (weight) -> A_SCALE := s_b ; cublas B == our A -> B_SCALE := s_a
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                          &sb_ptr, sizeof(sb_ptr)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                          &sa_ptr, sizeof(sa_ptr)));
  float alpha = 1.0f, beta = 0.0f;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  LT_CHECK(cublasLtMatmul(g_handle, p.op, &alpha, b.data_ptr(), p.la, a.data_ptr(),
                          p.lb, &beta, c.data_ptr(), p.lc, c.data_ptr(), p.lc,
                          &p.algo, g_ws, p.ws, stream));
  return c;
}

// ---------------------------------------------------------------------------
// Fused single-call wrapper around the CUTLASS block-scaled path: the s_a
// layout fix-up happens inside one op, so python/dispatch latency is paid once.
// ---------------------------------------------------------------------------
torch::Tensor fused_scaled_mm(torch::Tensor a, torch::Tensor sa, torch::Tensor b,
                              torch::Tensor sb, bool fast_accum) {
  at::cuda::CUDAGuard guard(a.device());
  // (M,KB) row-major -> (KB,M) row-major, viewed back as (M,KB) column-major
  torch::Tensor sa_cm = sa.t().contiguous().t();
  torch::Tensor sb_cm = sb.t();  // zero-copy: already (KB,NB) column-major
  return at::_scaled_mm(a, b.t(), sa_cm, sb_cm, c10::nullopt, c10::nullopt,
                        torch::kBFloat16, fast_accum);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lt_gemm", &lt_gemm, "block-scaled fp8 gemm via cublasLt",
        py::arg("a"), py::arg("sa"), py::arg("b"), py::arg("sb"),
        py::arg("sa_mode") = 3, py::arg("sb_mode") = 5, py::arg("fast_accum") = 0,
        py::arg("out") = c10::nullopt);
  m.def("lt_probe", &lt_probe, py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("sa_mode"), py::arg("sb_mode"), py::arg("fast_accum") = 0,
        py::arg("dtype") = 0);
  m.def("fused_scaled_mm", &fused_scaled_mm, py::arg("a"), py::arg("sa"),
        py::arg("b"), py::arg("sb"), py::arg("fast_accum") = false);
}
"""

_mod = None
_err: str | None = None


def load(verbose: bool = False):
    """Build/import the extension; returns None (and records why) on failure."""
    global _mod, _err
    if _mod is not None or _err is not None:
        return _mod
    try:
        from torch.utils.cpp_extension import load_inline

        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        incs = [os.path.join(_CU13, "include")]
        for cand in ("/usr/local/cuda/include",):  # only for the crt/* host shims
            if os.path.isdir(cand):
                incs.append(cand)
        _mod = load_inline(
            name="kb_fp8_lt",
            cpp_sources=_CPP,
            functions=None,
            extra_include_paths=incs,
            # torch 2.15 headers require C++20 (std::strong_ordering, std::bit_width)
            extra_cflags=["-O3", "-std=c++20"],
            extra_ldflags=[
                f"-L{os.path.join(_CU13, 'lib')}",
                "-l:libcublasLt.so.13",
                "-l:libcudart.so.13",
                f"-L{torch_lib}",
                "-lc10_cuda",
                "-ltorch_cuda",
                f"-Wl,-rpath,{os.path.join(_CU13, 'lib')}",
            ],
            verbose=verbose,
        )
    except Exception as e:  # pragma: no cover
        _err = f"{type(e).__name__}: {e}"
        if verbose:
            print("extension build failed:\n", _err, file=sys.stderr)
        _mod = None
    return _mod


def error() -> str | None:
    return _err


# cublasLtMatmulMatrixScale_t values (CUDA 13.2)
SCALE_SCALAR_32F = 0
SCALE_VEC16_UE4M3 = 1
SCALE_VEC32_UE8M0 = 2
SCALE_OUTER_VEC_32F = 3
SCALE_VEC128_32F = 4
SCALE_BLK128x128_32F = 5
