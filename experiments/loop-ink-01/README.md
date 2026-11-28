# Looped-Transformer Deep-Recurrence Scaling (`thinkingmachines/Inkling-2-Mini`)

`thinkingmachines/Inkling-2-Mini` (`loop_config`: `core_start=6, core_end=18, num_passes=3, gate_rank=64`)
is pre-cached in `HF_HOME` on the remote H100 worker.

## Rules
- **DO NOT MODIFY** `eval_loops.py`.
- **EDIT FREELY**: `loop_engine.py` (and any diagnostic/calibration helpers inside `experiments/loop-ink-01/`).
- Run on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/loop-ink-01/eval_loops.py"
  ```
