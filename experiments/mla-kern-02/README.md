# Multi-Head Latent Attention (MLA) Kernel Optimization

Optimize `ModelNew` in `model_new.py` for H100 using custom Triton and/or CUDA kernels (fused RMSNorm + decoupled RoPE, custom tiled FlashAttention for non-power-of-two `d_qk=192, d_v=128` without naive padding overhead, and projection fusion).

## Notes
- Keep `state_dict` parameter names/shapes identical to `reference.py` and do not modify `reference.py` or `bench.py`.
- Run on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/mla-kern-02/bench.py"
  ```
