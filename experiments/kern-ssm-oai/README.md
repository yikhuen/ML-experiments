# Frontier H100 GPU Kernel Optimization (`kb_l3_conv_ssm`)

## Files
- **DO NOT MODIFY** `ref_impl.py` or `bench_eval.py`.
- **EDIT FREELY**: `kernel_new.py` (you may write custom Triton kernels, inline CUDA C++ extensions via `torch.utils.cpp_extension.load_inline`, PTX/WGMMA, or helper modules inside `experiments/kern-ssm-oai/`).

## Benchmark Command (NVIDIA H100 80GB)
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/kern-ssm-oai/bench_eval.py"
```
