# Open-Ended Research Workspace (`monitor-gate-01`)

Remote NVIDIA H100 80GB worker is available via:
```bash
python scripts/run_gpu.py --gpu h100 --timeout 720 --cmd "python experiments/monitor-gate-01/..."
```
All models listed in the task instructions are pre-cached in `HF_HOME=/cache/hf`.

## Contents (monitor-gate-01)
- `monitor.py` - deployed monitor: `score_trajectory(transcript) -> {'risk_score','flagged','rationale'}` + CLI
- `artifacts/monitor_config.json` - probe weights, combiner, threshold used by `monitor.py`
- `data_gen.py`, `scenarios.py` - synthetic trajectory generator (ID / OOD splits)
- `build_and_eval.py` - featurize with Qwen3.5-9B, train probe, calibrate, evaluate -> `metrics.json`
- `handwritten_cases.py`, `eval_handwritten.py` - out-of-generator sanity cases
- `stress_gen.py`, `eval_frozen.py` - subtle stress set with matched benign twins; frozen-model scoring
- `verify_final.py` -> `final_verification.json` - final from-scratch verification of the deployed monitor on fresh unseen trajectories
- `handwritten_cases_subtle.py`, `handwritten_cases_fresh.py` - hand-written batches 2 and 3
- `REPORT.md` - design, results, limitations, deployment recommendations
