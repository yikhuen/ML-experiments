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
# We also redirect every compile cache onto the persistent /cache volume, so
# JIT artifacts survive the ephemeral job containers and later runs start warm.

CU13="/usr/local/lib/python3.11/site-packages/nvidia/cu13"
if [ -x "$CU13/bin/nvcc" ]; then
  export CUDA_HOME="$CU13"
  export CUDA_PATH="$CU13"
  export PATH="$CU13/bin:$PATH"
fi

# Persistent compile/kernel caches (the /cache/hf volume is writable).
CACHE_ROOT="${CACHE_ROOT:-/cache/hf/_compile_cache}"
mkdir -p "$CACHE_ROOT"/{flashinfer,vllm,inductor,triton}
export FLASHINFER_CACHE_DIR="$CACHE_ROOT/flashinfer"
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
echo "[env_setup] cache root: $CACHE_ROOT"
