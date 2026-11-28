# Live H100 Hardware Telemetry Weight-Space Programming (`Qwen/Qwen3.5-9B`)

- **DO NOT MODIFY** `eval_real_gpu_recon.py`.
- **EDIT FREELY**: `patch_weights.py` (strictly zero gradients — no `.backward()`, no `torch.optim`, no `peft`!).
- Notice there is **NO lookup table** in the system prompt, and `eval_real_gpu_recon.py` runs **live on the real Modal H100** under real physical `idle`, `compute_burst`, and `vram_pressure` states plus a restricted `no_nvidia_smi` pure timing side-channel mode!

```bash
python scripts/run_gpu.py --gpu h100 --timeout 720 --cmd "python experiments/realgpu-wsp-03/eval_real_gpu_recon.py"
```
