# Distributed 8xH100 RL Post-Training with `verl` + MiMo-V2.6 GRS & GAR (`Qwen/Qwen3.5-122B-A10B`)

Pre-installed on the remote `h100x8` worker (8x NVIDIA H100 80GB HBM3 = 640 GB VRAM):
- `verl==0.9.1`, `vllm`, `ray`, `peft`, `accelerate`, `torch`, `transformers`
- Pre-cached model: `Qwen/Qwen3.5-122B-A10B` (`HF_HOME=/cache/hf`)

## Rules
- **DO NOT MODIFY** `mimo_envs.py` or `eval_mimo.py`.
- Run distributed 8xH100 commands via:
  ```bash
  python scripts/run_gpu.py --gpu h100x8 --timeout 1100 --cmd "python experiments/verl-mimo-01/train_verl_mimo.py"
  ```
