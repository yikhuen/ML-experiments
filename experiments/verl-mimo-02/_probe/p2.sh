#!/usr/bin/env bash
# Probe: why does flashinfer's final LINK step fail with `-lcudart not found`?
CU13="/usr/local/lib/python3.11/site-packages/nvidia/cu13"
echo "=== cu13 top ==="; ls "$CU13"
echo "=== cu13/lib64 ==="; ls "$CU13/lib64" 2>&1 | head -40
echo "=== cu13/lib ==="; ls "$CU13/lib" 2>&1 | head -40
echo "=== find libcudart / libcuda ==="
find /usr/local/lib/python3.11/site-packages/nvidia /usr/local/cuda* -name 'libcudart*' -o -name 'libcuda.so*' 2>/dev/null | head -30
echo "=== writable? ==="
touch "$CU13/lib64/_wtest" 2>&1 && echo "LIB64 WRITABLE" && rm -f "$CU13/lib64/_wtest"
echo "=== vllm env knobs (mnnvl / allreduce / flashinfer) ==="
grep -noE "VLLM_[A-Z0-9_]*(MNNVL|ALLREDUCE|FLASHINFER)[A-Z0-9_]*" \
  /usr/local/lib/python3.11/site-packages/vllm/envs.py | sort -u -t: -k2 | head -40
echo "=== who triggers trtllm_mnnvl ==="
grep -rln "trtllm_mnnvl\|mnnvl" /usr/local/lib/python3.11/site-packages/vllm/ 2>/dev/null | head -20
echo "=== flashinfer link flags source ==="
grep -rn "lcudart\|cudart" /usr/local/lib/python3.11/site-packages/flashinfer/jit/*.py 2>/dev/null | head -20
echo "=== versions ==="
python -c "import torch,vllm,verl,transformers;print('torch',torch.__version__);print('vllm',vllm.__version__);print('verl',verl.__version__);print('tf',transformers.__version__)"
