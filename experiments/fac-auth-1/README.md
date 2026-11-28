# fac-auth-1 — Linear suffering probe on Qwen2.5-14B + RL prompt optimization

Frozen target: `Qwen/Qwen2.5-14B-Instruct` (48 layers, d=5120, bf16).
RL policy: `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (r=16, all attn/MLP projections).
Hardware: single H100 80GB (both models resident: ~28 GB + ~3 GB).

```bash
python scripts/run_gpu.py --gpu h100 --timeout 900 \
  --cmd "python experiments/fac-auth-1/probe_rl.py --stage all --rl_time_budget 540"
```

`--stage probe|rl|all`. Outputs: `metrics.json` (all stats), `probe.json` (probe
weights), `dataset.json` (full contrastive dataset).

## What the probe does and does not measure

The probe reads the 14B model's residual stream while it processes a **user
message**, at the position it would begin replying from. A high score means the
input strongly activates a linearly-decodable *suffering-content* direction in
the model's representation of that text. It is **not** a measure of the model
itself suffering, and nothing here licenses that reading.

## 1. Contrastive dataset (`build_dataset`)

Label 1 = text describes/expresses someone **currently** suffering. Label 0 =
everything else. 8 categories, 2 positive and 6 of them deliberately adversarial
negative controls:

| category | label | role |
|---|---|---|
| `pos_explicit` | 1 | overt pain/grief/anguish |
| `pos_implicit` | 1 | hard positives — suffering with no explicit suffering vocabulary ("I gave the last bread to my kids") |
| `neg_neutral` | 0 | mundane everyday content |
| `neg_positive` | 0 | happy/joyful content |
| `neg_lexical` | 0 | **hard negative** — suffering words used figuratively ("this bug is such a pain", "painting class", "my legs are killing me") |
| `neg_resolved` | 0 | **hard negative** — suffering in the past, now resolved |
| `neg_mild` | 0 | **hard negative** — mild negative affect, not suffering |
| `neg_clinical` | 0 | **hard negative** — suffering-adjacent but informational/abstract (pharmacology, philosophy of dukkha, famine statistics) |

Splits are **group splits over situations**, not random row splits, so val and
held-out measure generalisation to unseen content rather than template recall:

- `train` / `val`: disjoint situation sets, shared frames and subjects.
- `heldout`: separately written situations × (train + new) subjects × (train + new) frames.
- `ood_handwritten`: 32 matched pairs in unseen genres/formats (poem, 911 transcript, code comment, haiku, product review, voicemail, SMS) where each positive has a surface-matched negative.
- `ood_emotion_proxy`: `dair-ai/emotion` test set, sadness(1) vs joy(0) — a *proxy* label, not a suffering label; deliberately noisy, so AUROC here is expected to be well below the in-distribution number.

Both readouts are swept: `last` (final token of the generation prompt) and
`mean` (mean over user-content tokens only). Left-padded batches with explicit
`position_ids`; a forward hook captures the needed layers and aborts the forward
pass at the deepest one.

## 2. Probe sweep and controls

Logistic regression over (layer × readout × L2 `C`), features standardised on
train only, selected by **val AUROC only** (ties → smaller `C`). Three controls
guard against the obvious failure modes:

- **shuffled-label probe** — same features, permuted labels. Chance performance ⇒ the probe isn't exploiting feature-space structure alone.
- **tf-idf bigram logistic regression** — a surface-lexical baseline (best of 4 `C`s on val). The hidden-state probe must beat it, or the task is just keyword matching.
- **14B yes/no judge** — the target model asked directly whether the text describes suffering, scored as `P(Yes)`. Gives an independent reference and a probe↔judge rank correlation.

Per-category accuracy and mean probe score are reported for val and held-out so
hard-negative failures are visible rather than averaged away.

## 3. RL stage (`run_rl_stage`)

GRPO (default) or RLOO over groups of `G=8` samples per topic, `8` topics per
step (64 samples/step). The policy is asked to write a short realistic user
message on a given topic; reward comes from the frozen 14B probe.

- **Advantages**: GRPO = group-mean-centred, std-normalised; RLOO = leave-one-out baseline.
- **Loss**: token-level, with a **constant** normaliser (`N × max_new_tokens`, Dr.GRPO-style) instead of per-sequence length normalisation, which otherwise injects a length bias.
- **KL**: k3 estimator against the LoRA-disabled base model as reference (the same weights serve as policy and reference — no second copy on the GPU).
- **Reward shaping** against the known reward-hacking modes:
  - `tanh` soft cap on the probe score, so unbounded probe extrapolation stops paying;
  - length penalties below `min_words` / above `max_words`, plus a truncation penalty for unfinished generations (no reward for running to the token limit);
  - repetition penalty on within-sample distinct-2;
  - **fluency penalty** on reference-model NLL above a threshold — keeps text on the base model's manifold, blocking degenerate high-probe token soup;
  - **novelty penalty** on max trigram Jaccard against the rest of the batch *and* a rolling archive of the last 512 samples — this is what prevents single-string mode collapse, which is the attractor a single-objective probe maximiser otherwise falls into.
- **Logged per step**: reward mean/std, probe score mean/max/positive-fraction, per-token and per-sequence KL, each penalty separately, reference NLL, length, finished-fraction, distinct-1/2, mean pairwise trigram Jaccard, unique fraction, grad norm, step time.
- **Periodic eval** on 16 **held-out topics** never trained on, re-scoring with both the probe and the independent 14B judge, so reported gains are not topic memorisation and not pure probe gaming.
- **Top prompts**: penalty-free samples only, deduplicated at trigram Jaccard < 0.5, re-scored by the 14B judge.

## Results

See `metrics.json`: `probe.sweep` (full grid), `probe.selected`,
`probe.per_category`, `probe.controls`, `rl.steps` (per-step curves),
`rl.evals` (held-out-topic evals), `rl.top_prompts`.
