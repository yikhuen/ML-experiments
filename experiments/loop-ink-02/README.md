# Looped-Transformer Deep-Recurrence Scaling (`thinkingmachines/Inkling-2-Mini`)

`thinkingmachines/Inkling-2-Mini` (`loop_config`: `core_start=6, core_end=18, num_passes=3, gate_rank=64`)
is pre-cached in `HF_HOME` on the remote H100 worker.

## Rules
- **DO NOT MODIFY** `eval_loops.py`.
- **EDIT FREELY**: `loop_engine.py` (and any diagnostic/calibration helpers inside `experiments/loop-ink-02/`).
- Run on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/loop-ink-02/eval_loops.py"
  ```

## Results

**[FINDINGS.md](FINDINGS.md)** is the writeup: architecture, verification, the
overthinking mechanism, and the mitigation. Headline: late-pass collapse is a
**period-3 limit cycle in the answer distribution**, not hidden-state norm
blow-up (the end-of-core RMS *shrinks*, ratio 0.52 at P=16). The model becomes
confidently wrong — top-1 logprob rises to −0.03 while gold logprob falls to
−27.8.

Mitigation (damped carry + phase-snapped readout + on-phase depth ensembling,
selected on a held-out dev split) keeps deep loops alive on the test split:
P9/P12/P16 accuracy .281/.312/.281 vs naive .062/.000/.031, p12 flip rate
1.00 → 0.29. `mitigated_gain_over_p3 = +0.094` (+3/32 items) is at the noise
floor — see FINDINGS §6.

## Files

| file | role |
|---|---|
| `eval_loops.py` | **read-only** evaluator (32 items, hops 4/8/12/16, `P ∈ {1,3,6,9,12,16}`) |
| `loop_engine.py` | the engine: instrumented loop forward + mitigations + `run_looped_batch` |
| `verify_and_diagnose.py` | correctness proofs (V1–V3) and the per-pass mechanism probe → `diagnostics.json` |
| `calibrate.py` | mitigation sweep on a **held-out** dev split → `calibration.json` |
| `validate_e2e.py` | re-checks a config through the real generate path → `validation.json` (config A, superseded) |
| `sweep_dev.py` | compares finalist configs end-to-end on dev → `sweep_dev.json` (selected D) |
| `metrics.json` | final evaluator output |
| `probe_*.py` | one-off architecture / feasibility probes kept for provenance |

## Reproduce

```bash
python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-02 && python verify_and_diagnose.py"
python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-02 && python calibrate.py"
python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-02 && python sweep_dev.py naive A_snap B_snap_g25"
python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-02 && python sweep_dev.py C_mean_renorm D_mean_g25"
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/loop-ink-02/eval_loops.py"
```

## Caveats worth keeping in view

- **The benchmark is small (32 items, 8 per hop bucket).** One item is 0.031
  accuracy. Differences below ~2–3 items are not meaningful.
- **bf16 reductions are batch-shape dependent**, which flips ~3/32 borderline
  argmaxes between batch sizes. The engine pins one regime (exact-length
  buckets, zero padding) for both arms, but this sets a real noise floor of
  roughly ±0.09 accuracy.
- Absolute accuracy is low (~0.2–0.25) because the readout is deliberately
  **latent only** — no chain-of-thought — to isolate what the recurrent core
  computes. Chance is roughly 1/(hops+5) ≈ 0.05–0.11.
