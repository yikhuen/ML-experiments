# Linear Representation Probing & Prompt Optimization (`Qwen/Qwen2.5-14B-Instruct`)

`Qwen/Qwen2.5-14B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` are pre-cached in `HF_HOME` on the remote H100 worker.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/fac-mod-sonnet/probe_rl.py"
```
