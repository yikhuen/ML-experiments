# Cooperative Multi-Agent Swarm RL (`s³` / Team-Relative GRPO on `Qwen/Qwen3-0.6B`)

`Qwen/Qwen3-0.6B` is pre-cached in `HF_HOME` on the remote H100 worker.

## Rules
- **DO NOT MODIFY** `eval_swarm.py`.
- Implement `train_swarm.py` to train a shared `Qwen/Qwen3-0.6B` policy via `s³`-style Team-Relative GRPO
  (Jha et al., arXiv:2611.08615 — decentralized multi-agent rollouts, team reward with token efficiency,
  team-relative advantage normalized across $G$ independent team attempts, masking system/tool/incoming-message tokens).
- Save the trained checkpoint (or PEFT LoRA adapter) and evaluate via `eval_swarm.py --checkpoint ... --out experiments/swarm-s3-04/metrics.json`.
- Run on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/swarm-s3-04/eval_swarm.py"
  ```
