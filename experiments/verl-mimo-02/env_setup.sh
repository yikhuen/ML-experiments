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

# FIX 3 (the one that actually got vLLM to start): pointing CUDA_HOME at the
# cu13 package directly still breaks flashinfer's final LINK step:
#
#     c++ ... -L<cu13>/lib64 -L<cu13>/lib64/stubs -lcudart -lcuda -o ...
#     /usr/bin/ld: cannot find -lcudart: No such file or directory
#
# Two separate reasons, both from flashinfer hardcoding CUDA_HOME/lib64:
#   1. the cu13 *pip* package puts its shared objects in `lib/`, not `lib64/`,
#      so `-L<cu13>/lib64` points at a directory that does not exist; and
#   2. even in `lib/`, pip ships only versioned sonames (`libcudart.so.13`) --
#      there is no `libcudart.so` dev symlink, which is what `-lcudart` needs.
#      There is also no `lib64/stubs/libcuda.so` (the driver stub lives only in
#      the old CUDA 12.4 tree).
#
# So we synthesize a proper CUDA-toolkit-shaped directory on the persistent
# volume: bin/include/nvvm symlinked from cu13, a real `lib64/` holding both the
# versioned sonames and the missing `libfoo.so` dev symlinks, plus the 12.4
# libcuda.so driver stub (link-time only; the real driver is loaded at runtime).
# Verified end to end: the `trtllm_mnnvl_comm` module that was killing vLLM
# engine init now JIT-builds in ~5 s.
CU13="/usr/local/lib/python3.11/site-packages/nvidia/cu13"
CUDA_SHIM="${CUDA_SHIM:-/cache/hf/_cuda_shim}"
if [ -x "$CU13/bin/nvcc" ]; then
  if [ ! -e "$CUDA_SHIM/lib64/libcudart.so" ]; then
    echo "[env_setup] building CUDA shim at $CUDA_SHIM"
    rm -rf "$CUDA_SHIM"
    mkdir -p "$CUDA_SHIM/lib64/stubs"
    for d in bin include nvvm; do ln -sfn "$CU13/$d" "$CUDA_SHIM/$d"; done
    for f in "$CU13"/lib/*; do ln -sfn "$f" "$CUDA_SHIM/lib64/$(basename "$f")"; done
    # `-lfoo` needs an unversioned libfoo.so; pip ships only libfoo.so.N.
    for so in "$CU13"/lib/*.so.*; do
      b=$(basename "$so"); stem=${b%%.so.*}
      [ -e "$CUDA_SHIM/lib64/$stem.so" ] || ln -sfn "$so" "$CUDA_SHIM/lib64/$stem.so"
    done
    ln -sfn /usr/local/cuda-12.4/targets/x86_64-linux/lib/stubs/libcuda.so \
            "$CUDA_SHIM/lib64/stubs/libcuda.so"
  fi
  export CUDA_HOME="$CUDA_SHIM"
  export CUDA_PATH="$CUDA_SHIM"
  export PATH="$CUDA_SHIM/bin:$PATH"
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

# FIX 4: two of verl's hard dependencies are MISSING from the image --
# `torchdata` (ray_trainer.py:33 imports StatefulDataLoader at module top level)
# and `peft` (needed for LoRA). Without them `verl.trainer.main_ppo` cannot even
# be imported, so no training run is possible.
#
# The missing-peft failure is badly disguised: transformers' lazy module turns it
# into
#     ModuleNotFoundError: Could not import module 'MistralForSequenceClassification'
# which looks like a transformers-version incompatibility (verl 0.9.1 pins
# transformers<5.11, this image has 5.22.2) but is NOT -- verl/utils/model.py
# imports that symbol, transformers tries to resolve it, and the ImportError
# raised by the absent `peft` underneath gets reported as the symbol's name.
# With peft present, verl 0.9.1 imports cleanly against transformers 5.22.2.
#
# MUST be --no-deps: a plain `pip install torchdata` resolves torch 2.15.0 into
# the target dir, which then SHADOWS the image's torch 2.14.0+cu130 that
# vllm 0.34.0 is compiled against. Installed into the persistent volume so only
# the first job pays for it.
PYLIBS="${PYLIBS:-/cache/hf/_pylibs}"
if [ ! -d "$PYLIBS/peft" ] || [ ! -d "$PYLIBS/torchdata" ]; then
  echo "[env_setup] installing missing deps (torchdata, peft) into $PYLIBS"
  mkdir -p "$PYLIBS"
  pip install --quiet --no-deps --target "$PYLIBS" torchdata peft 2>&1 | tail -3
fi
export PYTHONPATH="$PYLIBS${PYTHONPATH:+:$PYTHONPATH}"

export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
# hf_transfer is no longer used by huggingface_hub; silence its deprecation warning.
unset HF_HUB_ENABLE_HF_TRANSFER

echo "[env_setup] nvcc      : $(command -v nvcc) ($(nvcc --version | tail -1))"
echo "[env_setup] CUDA_HOME : ${CUDA_HOME:-<unset>}"
echo "[env_setup] NVCC_FLAGS: ${NVCC_PREPEND_FLAGS:-<unset>}"
echo "[env_setup] cache root: $CACHE_ROOT"
echo "[env_setup] pylibs    : $PYLIBS"
