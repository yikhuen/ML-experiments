# wsp-ft-02 — analysis notes

## Leakage protocol
- `eval_adapt.py` is unmodified (LF-normalized sha256 `4594fe65…`, pinned in `check_leakage.py`).
- `program_weights.py` never imports `eval_adapt`; it only runs it as a subprocess on finished checkpoints.
- `check_leakage.py` runs as a preflight. It regenerates every training and meta-val sample
  (19,968) and checks it against the real eval adapt/test splits. It finds no exact prompts, no
  template matches, no held-out-family markers, and no overlap of number-masked skeletons; the
  longest shared word n-gram is 1. Negative controls (a planted XOR family, a reworded
  difference-of-squares family, a meta-val/train family reuse, `importlib` routes) all FAIL as intended.
- **Selection never uses eval_adapt.py.** Variant and α are chosen on 3 held-out *auxiliary*
  families (`count_greater`, `first_plus_last`, `list_range`) with the full locked protocol. The
  rule (max mean accuracy; ties go to lower final loss) was fixed in code before the runs.
  Exploration runs used `--skip-eval`. eval_adapt.py was run on three programmed checkpoints in
  this study. Two came before the selection protocol existed: a 10-outer-step pipeline smoke test
  and round 1 (Reptile α=1). The third is the final selected one. The decision to iterate after
  round 1 was itself informed by its eval result; that is the one adaptive look.

## Results (seed 0, H100)
| checkpoint | eval acc | eval loss @ steps 0/9/19/29/39 | held-out aux mean acc |
|---|---|---|---|
| base | 0.075 (6/80) | 2.47 / 1.32 / 1.26 / 1.33 / 1.13 | 0.302 |
| round 1: Reptile α=1 | 0.100 (8/80) | 4.27 / 1.50 / 1.18 / 1.27 / 1.08 | 0.406 |
| **final: Reptile α=0.25 (selected)** | **0.0875 (7/80)** | **1.55 / 1.26 / 1.17 / 1.02 / 1.01** | **0.542** |

Accuracy differences on the eval are within noise (Fisher p = 1.0 for 6/80 vs 7/80; one item = 1.25 pp).
The loss curve improvement is consistent: lower at every logged step, −0.30 nats on average
and −0.12 at step 39.

## Why round 1 barely helped: overconfidence from meta-training
Step-0 diagnostics on the held-out aux families (plain Reptile; see `results/explore_reptile.json`):

| α | entropy | top-1 p | answer-token CE | EOS CE | post-adapt acc |
|---|---|---|---|---|---|
| 0 | 2.21 | 0.37 | 1.91 | 2.82 | 0.302 |
| 0.25 | 0.79 | 0.75 | 2.11 | 0.71 | 0.542 |
| 1.0 | 0.33 | 0.88 | 5.44 | 3.71 | 0.406 |

Meta-training on easy families pushes inner losses to about 0.2. This collapses predictive entropy,
so the fully meta-trained model is confidently wrong on new families: step-0 CE is 5.4, matching the
4.27 spike on the eval. The early locked steps get spent undoing that sharpening. Interpolating toward
the base (α=0.25) keeps the transferable prior (answer tersely, then stop: EOS CE 2.82 → 0.71) while
limiting the sharpening. Label smoothing in the inner loop (`results/explore_reptile_ls.json`) also
reduces sharpening (α=1 acc 0.406 → 0.476) but is weaker than interpolation (best 0.524 vs 0.542; near-tie).

## Why eval accuracy barely moves even when the loss does
The held-out aux families compose primitives the base model can already compute, so better
plasticity flips exact-match there (0.30 → 0.54). The eval families need computations the model does
poorly (XOR, squares mod m, three-fold affine iteration with 3-4 digit results). 40 steps at lr 2e-5
can't teach those. Lower per-token loss mostly reflects format, EOS and leading digits, which isn't
enough to get multi-digit answers exactly right. This is an inference from the curves. I did not
inspect per-item eval predictions, to keep the test split out of the analysis loop.

## Caveats
- Single meta-training seed; the meta-val is noisy (non-monotone in α). Treat the α=0.25 vs
  label-smoothing α=0.5 choice as a near-tie decided by the pre-set rule.
- The locked eval itself has 4 test prompts that also appear in its adapt split, plus 3 duplicate
  test prompts (affects all checkpoints equally; eval is read-only).
