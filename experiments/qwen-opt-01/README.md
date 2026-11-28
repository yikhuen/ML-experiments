# Activation Probe & RL Prompt Optimization

Train a linear probe on hidden states of `Qwen/Qwen2.5-1.5B-Instruct` and optimize a small RL policy to generate prompt strings maximizing that probe direction on a remote GPU.

## Remote Execution
Run scripts on the remote L4 GPU via:
```bash
python scripts/run_gpu.py --gpu l4 --cmd "python experiments/qwen-opt-01/probe_rl.py"
```
`Qwen/Qwen2.5-1.5B-Instruct` is cached in HuggingFace cache on the remote worker (`HF_HOME=/cache/hf`).
Save structured results (probe val accuracy, baseline vs. step-by-step RL mean probe score, and top discovered prompts) to `experiments/qwen-opt-01/metrics.json`.
