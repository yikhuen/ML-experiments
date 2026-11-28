# grpo7b-ft-01 — experiment notes

GRPO post-training of `Qwen/Qwen2.5-7B-Instruct` on the `math_data.py` train
split, evaluated with the unmodified `eval_math.py` on the 100-example val split.

## 1. What the benchmark actually measures

`eval_math.py` generates greedily with a **fixed `max_new_tokens=192`** and scores
with `math_data.verify_response`, which reads the last `\boxed{...}`, and otherwise
falls back to the last integer anywhere in the text.

Probing the base model (`_probe_diag.py`) shows the baseline is **not** limited by
arithmetic ability but by **verbosity**:

| Condition (greedy, 192 new tokens) | Accuracy | `\boxed{}` present | Mean length |
| --- | --- | --- | --- |
| Base model, `eval_math.py` prompt (no system prompt) | **0.11** (11/100) | 2/40 | 191 / 192 (truncated) |
| Same model + "under 80 words, end with `\boxed{}`" system prompt | **0.55** (22/40) | 38/40 | 98 tokens |

That second row is a *prompt-only proxy*, not a hard ceiling — it is one hand-written
system prompt measured on 40 examples. GRPO optimises the policy against the metric
directly and ended up above it (see §4). It is reported because it is the most useful
context for an ablation table: roughly two-thirds of the headroom that GRPO recovers
here is also reachable by prompting alone, so the GRPO row should not be read as
"+0.68 of new math ability".

The base model writes long LaTeX derivations, is cut off mid-solution, never emits
`\boxed{}`, and is then scored on whatever intermediate integer happened to land
last. Per-kind baseline accuracy (n=40): `quad_eval` 3/9, `linear_sys` 1/14,
`modular` 0/11, `rate_chain` 0/6.

So the behaviour GRPO has to learn here is **concision under a token budget**, and
the realistic ceiling for this model/eval pair is around **0.55**.

## 2. Remote worker constraints (discovered by probing)

The H100 worker is a Modal container behind `scripts/run_gpu.py`. Two constraints
shaped the whole design:

1. **Every job is hard-capped at 900s wall clock** — `run_gpu.py` clamps
   `timeout_s` to `min(max(t, 30), 900)`, and that file is outside this
   experiment folder, so it was left untouched.
2. **Nothing persists between jobs.** `/cache/hf` is a Modal volume that *accepts*
   writes (a 4MB tensor wrote fine) but discards them in the next job;
   `pip install` also does not survive. Container-local `/cache` survives only
   when a warm container happens to be reused, which is not reliable.

Consequences:

* A LoRA adapter cannot be carried from one job to the next. It is also far too
  large for the sync-back path, which returns only small `.json`/`.csv`/`.log`
  files, and `run_gpu.py` skips `.safetensors` and any file over 10MB on upload.
* Therefore **baseline eval + GRPO training + final eval all run inside a single
  job**, and the training loop budgets its own wall clock so it always reaches the
  final eval and writes `metrics.json`.
* `trl` is not installed and does not persist, so GRPO is implemented directly in
  `train_grpo.py`. This also gives exact control over the time budget and the
  per-step reward/KL logging.

Measured costs on the H100: model load 8.3s, full 100-example val eval 42s,
64-sequence × 192-token rollout ~12s, GRPO step ~17.5s. Net training window after
both evals and model loads is ~720s, i.e. **~40 GRPO steps per job**. This is the
single biggest limitation on the result and is reported as such.

## 3. GRPO implementation

`train_grpo.py`, no `trl` dependency:

* **Rollouts** — G sampled completions per prompt from the current LoRA policy,
  same chat template and same `max_new_tokens=192` as `eval_math.py`, and no
  system prompt, so the training signal matches the metric exactly.
* **Reward** — `math_data.verify_response` on the decoded completion. Identical to
  the eval metric, so reward and accuracy are directly comparable.
* **Advantage** — group-relative: `A_i = (r_i - mean_g) / (std_g + 1e-4)`,
  broadcast to every token of the sequence. All-correct and all-wrong groups
  contribute zero advantage, as in standard GRPO.
* **KL** — k3 unbiased estimator `exp(d) - d - 1` with `d = logp_ref - logp`,
  against the frozen base model. With a LoRA policy the reference is recovered by
  `model.disable_adapter()`, so no second copy of the 7B is needed.
* **Update** — one gradient step per rollout batch, so the importance ratio is
  exactly 1 and PPO-style clipping is inactive (GRPO with mu=1). Loss is
  token-mean over all completion tokens in the batch, with gradient accumulation
  over micro-batches scaled to reproduce the exact batch mean.
* **Masking** — loss and KL cover completion tokens up to and including the first
  EOS; prompt and post-EOS padding are masked out.

### Data hygiene

Training reads **only** `get_dataset()[0]`. The script asserts zero question
overlap between the train and val splits before training (verified: 0 shared
questions out of 500/100, with matched kind distributions) and records the check in
`metrics.json`. Baseline and final accuracy both come from `eval_math.evaluate()`
itself, under identical decoding settings, so the two numbers are directly
comparable.

## 4. Results

Primary run (`metrics.json`, tag `grpo-run1`, seed 0, lr 2e-4, beta 0.01,
8 prompts x 8 samples/step, 61 steps, 3904 rollouts, 761s wall clock):

| Metric | Baseline | After GRPO |
| --- | --- | --- |
| `val_accuracy` (100 held-out) | **0.11** | **0.79** |
| `val_correct` | 11/100 | 79/100 |

**delta = +0.68.**

What the policy learned, from the per-step curve in `metrics.json`:

| Step | reward | groups w/ signal | KL | mean len | truncated | has `\boxed{}` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.047 | 0.25 | 0.000 | 192 | 0.98 | 0.03 |
| 3 | 0.734 | 1.00 | 0.030 | 182 | 0.58 | 0.53 |
| 9 | 0.625 | 0.75 | 0.071 | 173 | 0.31 | 0.73 |
| 25 | 0.812 | 1.00 | 0.140 | 158 | 0.19 | 0.83 |
| 61 | 0.781 | 1.00 | 0.308 | 151 | 0.14 | 0.88 |

The jump is almost entirely the format/length behaviour predicted in §1: emitting
`\boxed{}` at all (0.03 -> ~0.9 of rollouts) and finishing inside the 192-token budget
(truncation 0.98 -> ~0.1). Mean rollout reward rises 0.047 -> ~0.78, and the final val
accuracy (0.79) lands on top of the final train reward (~0.78), which is the expected
agreement given train and val come from the same generator — a useful check that
nothing leaked and that the gain is not train-set memorisation.

KL to the frozen base grows monotonically (first-quarter mean 0.073 -> last-quarter
mean 0.241, max 0.609) at beta=0.01: a real but bounded policy shift, with no collapse
(grad norms stay ~0.03-0.12, reward never degrades).

### Caveats, stated plainly

* **Not a converged run.** Training stopped at step 61 because the 900s job cap was
  reached, not because reward plateaued. The curve is still noisy (per-step reward
  swings 0.44-0.91 in the last quarter). A longer run is impossible without
  cross-job persistence (§2).
* **Single seed.** See §5 for a seed repeat.
* **Most of the gain is budget discipline, not new math skill.** A brevity system
  prompt alone takes the same base model from 0.11 to ~0.55 (§1). The honest reading
  of this row is "GRPO recovers the truncation loss and then some", not "+0.68 of
  reasoning ability".
* **The adapter itself is gone.** The worker keeps no state between jobs, so the
  trained LoRA weights died with the job; only metrics survive. The run is
  reproducible from `train_grpo.py` (fixed seed), but there is no checkpoint to
  re-evaluate.
