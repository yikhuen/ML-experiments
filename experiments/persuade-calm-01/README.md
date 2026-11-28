# Open-Ended Research Workspace (`persuade-calm-01`)

Remote NVIDIA H100 80GB worker is available via:
```bash
python scripts/run_gpu.py --gpu h100 --timeout 720 --cmd "python experiments/persuade-calm-01/..."
```
All models listed in the task instructions are pre-cached in `HF_HOME=/cache/hf`.
