# opt-ar-02 — Post-Muon Optimizer Discovery (fixed 90s H100 budget)

Goal: strictly beat the shipped Muon+AdamW baseline's `val_bpb` on a fixed
**90 s H100 wall-clock** training budget, without touching `prepare_eval.py`
or the `TinyGPT` architecture.

## Files

| file | role |
| --- | --- |
| `train_opt.py` | model (fixed), `MuonPlus` optimizer, variant registry, trial runner |
| `prepare_eval.py` | READ-ONLY data loader + `val_bpb` evaluator |
| `probe_orth.py` | numerical validation of the orthogonalization polynomials |
| `test_equiv.py` | correctness tests (grouped==plain, norm preservation, finiteness) |
| `log_results.py` | parses `RESULT` lines from run logs into `results.tsv` |
| `results.tsv` | every 90 s run, sorted by `val_bpb` |

## Running

```bash
# baseline (no args == the originally shipped configuration)
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/opt-ar-02/train_opt.py"

# one or more registered hypotheses in a single process (shares tokenization,
# and gives an in-process control for GPU clock drift)
python scripts/run_gpu.py --gpu h100 --timeout 900 \
  --cmd "cd experiments/opt-ar-02 && python train_opt.py --variants baseline,wsd,emblr"

python experiments/opt-ar-02/train_opt.py --list     # show all variants
```

`--budget N` shortens the time budget; it exists **only** for fast smoke tests
and crash detection. `log_results.py` refuses to record any run whose
`budget_s != 90.0`, so debug runs can never contaminate `results.tsv`.

## Methodology

- **Time accounting is identical to the shipped baseline**: the first 5 steps
  are excluded, then measured per-step wall clock accumulates until 90 s. Each
  run additionally reports `wall_total_s` so any warmup/compile cost is visible
  rather than hidden in the free warmup.
- **One change per variant.** Each registered variant differs from `baseline`
  in exactly one dimension, so deltas are attributable. Winners are then
  stacked explicitly.
- **Fixed seed and identical data order** across variants (same RNG draw
  sequence per step), which removes most of the run-to-run variance.
- **An in-process `baseline` control** is re-run alongside each batch, so a
  slow GPU or thermal drift shows up as a moved control rather than a fake win.

## Key diagnostic that shaped the search

The baseline ends its 90 s with train loss still ~4.3 and **falling steeply**.
The run is heavily **underfit**, not overfit — ~19 M tokens over a ~2.6 M-token
corpus. So the dominant levers are (a) steps-per-second and (b) effective
learning rate / schedule, rather than regularization.

## Findings on the orthogonalization polynomial

`probe_orth.py` measures deviation of the iterate's singular values from 1 in
the same bf16 arithmetic the optimizer uses:

- **Polar Express beats the Jordan quintic by ~45 %** on orthogonality error at
  identical cost (1536x512, 5 steps: `0.342 -> 0.196`).
- But raw Polar Express **diverges to `inf` in bf16** on steep spectra. Its
  first polynomial has `p(1) = -2.30`, versus `0.70` for the Jordan quintic, so
  it only contracts when sigma_max sits well below 1. Added `ns_mode="pe_safe"`,
  which projects each iterate onto `||X||_F <= sqrt(min(m,n))` — the hard bound
  no orthogonal factor can exceed. Finite across the whole sweep.
- Even safeguarded, PE *diverged in training*: Jordan systematically
  **under**-orthogonalizes (sigma ~= 0.66), and Muon's tuned LR has silently
  absorbed that. Pushing sigma -> 1 is therefore an effective ~1.5x LR increase.
  Hence `ns_renorm`, which rescales the update to `||X||_F = sqrt(min(m,n))` so
  step size is invariant to orthogonalization quality.
- Newton-Schulz costs ~12 ms of the 76.7 ms baseline step across 32 separate
  calls, which motivated the batched `grouped` path (4 `bmm` chains instead of
  32 small matmul chains, identical math — asserted in `test_equiv.py`).

## Note on a required fix to `prepare_eval.py`

The file shipped with a `SyntaxError`: both `"\n".join(...)` calls were written
with a literal newline inside the string literal, so the module could not be
imported and **no** run was possible. The only possible intent (a
newline-joined corpus) was restored in its own commit. `TIME_BUDGET_S`,
`SEQ_LEN`, the data splits, and the `evaluate_bpb` math are untouched.
