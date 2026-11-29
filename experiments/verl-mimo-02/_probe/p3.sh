#!/usr/bin/env bash
# Probe 3: (a) validate the CUDA_HOME "lib64 shim" fixes flashinfer's link step,
#          (b) dump verl's advantage-estimator plumbing so GAR can hook in exactly.
set -u
CU13="/usr/local/lib/python3.11/site-packages/nvidia/cu13"
SHIM=/cache/hf/_cuda_shim

echo "##### (a) BUILD SHIM #####"
rm -rf "$SHIM"; mkdir -p "$SHIM/lib64/stubs"
for d in bin include nvvm; do ln -sfn "$CU13/$d" "$SHIM/$d"; done
for f in "$CU13"/lib/*; do ln -sfn "$f" "$SHIM/lib64/$(basename "$f")"; done
# create the missing `libfoo.so` dev symlinks that `-lfoo` needs
for so in "$CU13"/lib/*.so.*; do
  b=$(basename "$so"); stem=${b%%.so.*}
  [ -e "$SHIM/lib64/$stem.so" ] || ln -sfn "$so" "$SHIM/lib64/$stem.so"
done
ln -sfn /usr/local/cuda-12.4/targets/x86_64-linux/lib/stubs/libcuda.so "$SHIM/lib64/stubs/libcuda.so"
ls -l "$SHIM/lib64/libcudart.so" "$SHIM/lib64/stubs/libcuda.so"

export CUDA_HOME="$SHIM" CUDA_PATH="$SHIM" PATH="$SHIM/bin:$PATH"
export NVCC_PREPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
echo "nvcc: $(command -v nvcc)"; nvcc --version | tail -1

echo "##### (b) REPLICATE THE EXACT FAILING LINK #####"
cd /tmp && cat > t.cu <<'EOF'
#include <cuda_runtime.h>
extern "C" int probe() { int n=0; cudaGetDeviceCount(&n); return n; }
EOF
nvcc -c t.cu -o t.o -Xcompiler -fPIC --compress-mode=size 2>&1 | tail -5
echo "nvcc compile rc=$?"
c++ t.o -shared -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib64/stubs" -lcudart -lcuda -o t.so 2>&1 | tail -5
echo "LINK rc=$? ; result:"; ls -l /tmp/t.so 2>&1

echo "##### (c) REAL FLASHINFER JIT OF THE MODULE THAT DIED #####"
python - <<'EOF' 2>&1 | tail -25
import os, time
t0=time.time()
try:
    from flashinfer.comm.trtllm_mnnvl_ar import gen_trtllm_mnnvl_comm_module as g
except Exception as e:
    try:
        from flashinfer.comm.trtllm_mnnvl_ar import get_trtllm_mnnvl_comm_module as g
    except Exception as e2:
        print("IMPORT FAIL", e, "|", e2); g=None
if g:
    m = g()
    try: m.build_and_load()
    except Exception as e: print("BUILD FAIL:", type(e).__name__, str(e)[:900])
    else: print(f"FLASHINFER JIT BUILD OK in {time.time()-t0:.1f}s")
EOF

echo "##### (d) VERL ADV-ESTIMATOR PLUMBING #####"
V=/usr/local/lib/python3.11/site-packages/verl
echo "--- AdvantageEstimator enum ---"
grep -n "class AdvantageEstimator" -A 25 $V/trainer/config/algorithm.py $V/trainer/ppo/core_algos.py 2>/dev/null | head -40
echo "--- register_adv_est + get_adv_estimator_fn ---"
grep -n "def register_adv_est" -A 30 $V/trainer/ppo/core_algos.py | head -45
echo "--- compute_grpo_outcome_advantage signature ---"
grep -n "def compute_grpo_outcome_advantage" -A 45 $V/trainer/ppo/core_algos.py | head -60
echo "--- the generic compute_advantage caller ---"
grep -rn "def compute_advantage" -A 60 $V/trainer/ppo/ray_trainer.py | head -80
