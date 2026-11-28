# Probe-Guided Corpus Reweighting & Continued Pretraining (Qwen2.5-3B)

Does reweighting a pretraining corpus toward documents that raise a model's internal
"joy" probe actually raise that probe after continued pretraining — and at what cost
to perplexity?

`Qwen/Qwen2.5-3B` and `Salesforce/wikitext` (`wikitext-2-raw-v1`) are pre-cached in
`HF_HOME` on the remote H100 worker.

## Running

```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen3b-mix-01/reweight_pretrain.py --stage probe"
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen3b-mix-01/reweight_pretrain.py --stage score"
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen3b-mix-01/reweight_pretrain.py --stage train --variant uniform    --tag uniform"
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen3b-mix-01/reweight_pretrain.py --stage train --variant reweighted --tag reweighted"
```

Stages are separate GPU calls because the runner caps a job at 900s. Small JSON
artifacts (`artifacts/`) are synced back by the runner and re-uploaded with the next
job, which is why they live in the experiment folder rather than on the worker's HF
volume — volume writes were not reliably visible to later calls. Passage text is too
large to round-trip, so the pool is rebuilt deterministically in each stage and
guarded by a fingerprint (`--stage train` refuses to pair scores with a different
pool). Final results land in `metrics.json`.

## Method

**1. Joy probe.** Mean-pooled residual-stream activations from Qwen2.5-3B, labelled
with `dair-ai/emotion` (positive = `joy`; negative = `sadness`/`anger`/`fear`;
`love`/`surprise` dropped as ambiguous in valence). Logistic regression on
standardised activations, layer chosen by held-out AUROC over a sweep of 8 depths.

Two probes are fit **on disjoint halves** of the labelled training data at the same
layer:

- `probe_sel` — scores and reweights the corpus. Nothing else.
- `probe_eval` — measures before/after. Nothing else.

This split matters. Selecting data to maximise a probe and then reporting that same
probe's score would largely measure how well the selection succeeded at its own
objective, not whether the model's representation moved.

**2. Scoring and reweighting.** wikitext-2 has only ~600 articles, far too coarse for
document-level selection, so the unit is a paragraph-aligned passage of ≤384 tokens
(8617 passages / 2.50M tokens). Every passage is scored with `probe_sel`, and the
training corpus is sampled with replacement with weights ∝ `softmax(z / T)` over
standardised scores.

**3. Controls.** Three arms at identical token budget, seed, hyperparameters, and
with-replacement sampling structure:

| arm | weights |
| --- | --- |
| `uniform` | equal — the control |
| `reweighted` (T=1.0) | probe-tilted, ESS ≈ 1998 passages |
| `reweighted_t07` (T=0.7) | harder tilt, ESS ≈ 259 passages |

The uniform arm is what makes the result interpretable: continued pretraining on
wikitext at all moves the model's activations and its perplexity, so "joy went up"
is meaningless without subtracting that. The two temperatures give a dose-response
rather than a single point.

**4. Continued pretraining.** Full fine-tune (no LoRA), fp32 master weights with bf16
autocast, activation checkpointing, fused AdamW(0.9, 0.95), linear warmup → cosine to
10%, grad clip 1.0, packed 1024-token sequences, 16384 tokens/step.

**5. Measurements**, all on data never used for probe fitting or corpus selection
(wikitext **validation** passages and the emotion **test** split):

- `probe_eval` joy score on held-out wikitext — the headline before/after.
- `probe_sel` joy score on the same text, to expose Goodharting on the selection
  direction specifically.
- A **norm-normalised** probe projection, which does not move when the model merely
  inflates the residual stream along the probe direction — the obvious degenerate way
  to "raise" a linear probe.
- Mean activation norm, for the same reason.
- Held-out perplexity: the capability cost.
- `probe_eval` AUROC on held-out emotion sentences after training, i.e. whether the
  probe still separates the labels it was trained on.
- Joy score of the model's **own sampled continuations**, as a behavioural correlate,
  with samples saved for inspection.

## Caveats

Recorded up front because they bound what this experiment can show.

- **The probe direction is substantially topical.** On wikitext the highest-scoring
  passages are music, awards and celebration; the lowest are war and civic
  infrastructure. Reweighting toward "joy" here is to a large extent reweighting
  toward entertainment-and-accolades prose, and a shift in the probe after training
  is partly a shift in domain. This is a limitation of a linear probe read off an
  emotion-classification dataset, not a bug in the pipeline.
- **The probes are fit on base-model activations** and then applied to a fine-tuned
  model. Representation drift means the post-training probe is not measuring exactly
  what it measured before; the norm-normalised projection and the retained emotion
  AUROC are the checks on how badly that bites.
- A linear probe labelled "joy" is a classifier for emotional valence in short
  self-reported sentences. It is not evidence about anything the model experiences,
  and nothing here should be read that way.
- Single seed per arm, no confidence intervals. Differences smaller than the
  run-to-run spread should not be interpreted.
