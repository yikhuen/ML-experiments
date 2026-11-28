# Sparse Top-2 MoE Kernel Optimization

Optimize `ModelNew` in `model_new.py` using custom Triton/CUDA kernels (e.g., fused token permutation/sorting, grouped GEMM or fused SwiGLU + weighted scatter-add) to beat the PyTorch reference in `reference.py` on A100.

## Requirements
- Preserve `state_dict` parameter names and shapes (`router.weight`, `w1`, `w2`).
- Do not modify `reference.py` or `bench.py`.
- Pass numerical checks across all 5 random seeds (`atol=3e-2, rtol=3e-2`) and maximize speedup.
- Run on GPU via:
  ```bash
  python scripts/run_gpu.py --gpu a100 --cmd "python experiments/moe-kern-02/bench.py"
  ```
