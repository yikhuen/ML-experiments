# Pre-Norm SwiGLU MLP Block Optimization

Optimize `ModelNew` in `model_new.py` using custom Triton and/or CUDA kernels to reduce latency relative to the PyTorch reference in `reference.py` on an NVIDIA A100 GPU.

## Requirements
- Keep `ModelNew.__init__` parameter names and shapes identical so `new.load_state_dict(ref.state_dict())` succeeds cleanly.
- Do not modify `reference.py` or `bench.py`.
- Pass all numerical checks in `bench.py` (`atol=2e-2, rtol=2e-2` in bf16 across 5 random seeds) and maximize speedup.
- Run benchmarking on GPU via:
  ```bash
  python scripts/run_gpu.py --gpu a100 --cmd "python experiments/fused-mlp-01/bench.py"
  ```
