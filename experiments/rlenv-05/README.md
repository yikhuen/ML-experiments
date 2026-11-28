# Coding RL Environment Suite (`Qwen/Qwen3.5-9B` Rollout Calibration)

`Qwen/Qwen3.5-9B` is pre-cached in `HF_HOME` on the remote H100 worker.

## Files
- **DO NOT MODIFY** `eval_rlenv.py`.
- **EDIT FREELY**: `env_suite.py` (and any helper modules inside `experiments/rlenv-05/`).

## Commands
- Fast verifier & mutation audit (<5s, local or remote):
  ```bash
  python experiments/rlenv-05/eval_rlenv.py --static-only
  ```
- Full H100 rollout calibration with `Qwen/Qwen3.5-9B` (writes `experiments/rlenv-05/metrics.json`):
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/rlenv-05/eval_rlenv.py"
  ```
