#!/usr/bin/env bash
# Toolchain + cache setup for the h100x8 worker.
#
# WHY THIS EXISTS
# ---------------
# The worker image ships torch 2.14.0+cu130 (CUDA 13.0 build) but puts CUDA
# *12.4*'s nvcc on PATH. flashinfer's JIT compiler
# (flashinfer/jit/core.py:781) unconditionally passes `--compress-mode=size`,
# a flag only understood by nvcc >= 12.8. With the 12.4 nvcc this makes every
# flashinfer JIT build die with:
#
#     nvcc fatal   : Unknown option '--compress-mode=size'
#     ninja: build stopped: subcommand failed.
#
# which surfaces as an opaque "Engine core initialization failed" from vLLM.
#
# A matching CUDA 13.5 nvcc is bundled inside the torch wheel's nvidia/cu13
# package, so we point CUDA_HOME/PATH at it.
#
# FIX 2 (needed once FIX 1 is in place): that bundled nvidia/cu13 package is
# itself internally inconsistent -- its nvcc is 13.5 (V13.5.37) but its runtime
# headers declare `CUDART_VERSION 13000` (i.e. CTK 13.0). flashinfer compiles
# against its own vendored CCCL, whose cuda_toolkit.h hard-fails unless the
# compiler version EQUALS the toolkit header version:
#
#     flashinfer/data/cccl/libcudacxx/include/cuda/std/__cccl/cuda_toolkit.h:41:
#     error: "CUDA compiler and CUDA toolkit headers are incompatible"
#
# CCCL provides an explicit opt-out for exactly this ("some users might want to
# use a newer version of the CTK than the compiler ships"), so we define it via
# NVCC_PREPEND_FLAGS, which nvcc applies to every invocation. 13.5-vs-13.0 is
# ABI-compatible within the major version, so this is safe here.
#
# We also redirect every compile cache onto the persistent /cache volume, so
# JIT artifacts survive the ephemeral job containers and later runs start warm
# (a single flashinfer kernel takes ~60 s to build).

CU13="/usr/local/lib/python3.11/site-packages/nvidia/cu13"
if [ -x "$CU13/bin/nvcc" ]; then
  export CUDA_HOME="$CU13"
  export CUDA_PATH="$CU13"
  export PATH="$CU13/bin:$PATH"
fi

export NVCC_PREPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"

# Persistent compile/kernel caches (the /cache/hf volume is writable).
CACHE_ROOT="${CACHE_ROOT:-/cache/hf/_compile_cache}"
mkdir -p "$CACHE_ROOT"/{fi_workspace,vllm,inductor,triton}
# flashinfer derives its cache as $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer
# (jit/env.py:66-70); FLASHINFER_CACHE_DIR is a derived constant, NOT an input.
export FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/fi_workspace"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"

export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
# hf_transfer is no longer used by huggingface_hub; silence its deprecation warning.
unset HF_HUB_ENABLE_HF_TRANSFER

echo "[env_setup] nvcc      : $(command -v nvcc) ($(nvcc --version | tail -1))"
echo "[env_setup] CUDA_HOME : ${CUDA_HOME:-<unset>}"
echo "[env_setup] NVCC_FLAGS: ${NVCC_PREPEND_FLAGS:-<unset>}"
echo "[env_setup] cache root: $CACHE_ROOT"
