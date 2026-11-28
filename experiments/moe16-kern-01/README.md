# DeepSeek-V3 Fine-Grained MoE Kernel Optimization (H100)

Optimize `ModelNew` in `model_new.py` using custom Triton/CUDA kernels (fused sigmoid top-4 routing + token permutation, grouped expert GEMM / fused SwiGLU, weighted scatter-add + shared expert fusion) on NVIDIA H100.

## Notes
- Keep `state_dict` parameter names/shapes identical to `reference.py` and do not modify `reference.py` or `bench.py`.
- Run on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/moe16-kern-01/bench.py"
  ```
