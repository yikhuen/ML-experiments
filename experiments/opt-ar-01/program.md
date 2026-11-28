# Autoresearch: Post-Muon Optimizer Discovery (Fixed 90s H100 Budget)

## Rules
- **DO NOT MODIFY** `prepare_eval.py` or the fixed `TinyGPT` architecture (`vocab_size=151936, d=512, depth=8, n_heads=8`) or `TIME_BUDGET_S=90.0`.
- **EDIT FREELY**: Optimizer, update rule, weight-space constraints, curvature preconditioning, LR/momentum/WD schedule, and numerical efficiency inside `train_opt.py`.
- Primary metric: **`val_bpb`** (lower is better) in the exact 90s H100 wall-clock training budget.
- Research directions to test: Hyperball / spherical weight-norm constrained updates, SOAP / Shampoo / Kronecker-factored preconditioning, Cautious Muon, Polar Express / Dion low-rank orthogonalization, MARS variance reduction, decoupled spectral scaling, NorMuon, WSD / cosine cooldown schedules.
- Run baseline first, log to `results.tsv`, iterate at least 5 real hypotheses keeping improvements and reverting regressions, and commit & push frequently!
