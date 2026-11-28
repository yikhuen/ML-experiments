# Smoke run (8 items, 2 per hop bucket) — H100, 77 s

Engine verified: `passes_observed == num_passes` and `passes_observed_ok=True` in all four
configurations, so the core-exit hook fires exactly once per pass.

```
[mit=0 p= 3]   6.0s ( 755ms/item) acc=0.50 passes_observed=3  ok=True
   norms={1: 185.7, 2: 196.1, 3: 211.7}
   cos  ={2: 0.896, 3: 0.157}
[mit=0 p=12]  21.6s (2703ms/item) acc=0.12 passes_observed=12 ok=True
   norms={1: 185.7, 2: 196.1, 3: 211.7, 4: 141.8, 5: 172.4, 6: 192.7,
          7: 141.3, 8: 156.7, 9: 165.9, 10: 136.9, 11: 146.3, 12: 160.0}
   cos  ={2: 0.896, 3: 0.157, 4: 0.496, 5: 0.761, 6: 0.585,
          7: 0.578, 8: 0.836, 9: 0.779, 10: 0.844, 11: 0.875, 12: 0.853}
   growth=0.862  osc=0.196
[mit=1 p= 3]   5.7s acc=0.12   norms={1: 185.7, 2: 200.3, 3: 205.0}
[mit=1 p=12]  19.6s acc=0.25   growth=0.885 halt=0.021@11.99
```

## Finding 1 — the overthinking mechanism is NOT norm explosion
`norm_growth_ratio` is **0.86** at p=12: the residual stream *shrinks* with depth. The gate's
`(1 - forget) ∈ (0,2)` expansion hypothesis from FINDINGS.md does not fire in practice. So a
residual-norm cap and a carry clamp are treating a problem this model does not have.

## Finding 2 — the core runs a period-3 limit cycle
Per-pass norms group into clean triplets that decay cycle over cycle:

| cycle | passes | norms |
|---|---|---|
| 1 | 1-3 | 185.7, 196.1, 211.7 |
| 2 | 4-6 | 141.8, 172.4, 192.7 |
| 3 | 7-9 | 141.3, 156.7, 165.9 |
| 4 | 10-12 | 136.9, 146.3, 160.0 |

Within every cycle the norm rises, then drops sharply at the cycle boundary. The consecutive-pass
cosine shows the same period: a near-orthogonal rotation at pass 3 (**0.157**), then a repeating
(low, high, mid) pattern. The weight-tied core, run past its trained depth of 3, has learned a
**period-`num_passes` cycle** rather than a fixed point.

This predicts that accuracy depends on `p mod 3` — readout is only phase-aligned with training when
`p ≡ 0 (mod 3)`. Consistent with the full-benchmark numbers measured so far:
`p=1 → 0.000` (1 mod 3 = 1), `p=3 → 0.219` (aligned), `p=16 → 0.000` (16 mod 3 = 1).
**To be tested directly** before any mitigation is built on it.

## Finding 3 — mitigations must be inert at the trained depth
`mit=1, p=3` scored 0.12 against naive's 0.50, and its norms differ from pass 2 onward
({185.7, 200.3, 205.0} vs {185.7, 196.1, 211.7}). The carry clamp and residual-norm cap were
applied at *every* pass, so they perturbed the trained computation and damaged the baseline.
Every mitigation must be gated to passes beyond `TRAINED_PASSES`, making `p <= 3` bit-identical
to naive.

## Budget
~`230 + 205*p` ms per item. Full evaluator grid (6 depths x 32 items x 2 modes) projects to
~705 s + 16 s load, against the hard 900 s `run_gpu` cap — tight, so `MAX_NEW_TOKENS` is trimmed.
