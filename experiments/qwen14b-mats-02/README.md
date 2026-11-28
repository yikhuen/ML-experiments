# Activation Probe & RL Prompt Optimization (Qwen2.5-14B)

`Qwen/Qwen2.5-14B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` are pre-cached in `HF_HOME` on the remote H100 worker.

Run scripts on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen14b-mats-02/probe_rl.py"
```
