# Probe-Guided Corpus Reweighting & Continued Pretraining (Qwen2.5-3B)

`Qwen/Qwen2.5-3B` and `Salesforce/wikitext` (`wikitext-2-raw-v1`) are pre-cached in `HF_HOME` on the remote H100 worker.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --timeout 880 --cmd "python experiments/qwen3b-mix-02/reweight_pretrain.py"
```
Plumbing test (~45s): add `--smoke`.

## Pipeline

`reweight_pretrain.py` runs the whole experiment in one invocation (the worker
caps each run at 900s, and `/cache` does **not** persist between runs, so the
pipeline cannot be split into stages):

1. **Load** Qwen2.5-3B, fp32 weights with bf16 autocast compute.
2. **Fit probe.** Logistic regression on mean-pooled `hidden_states[18]` (of 36
   layers) over a contrast set of 60 distress / 60 neutral first-person
   statements (`probe_data.py`). Fit on 40+40, held out 20+20. The feature
   standardiser and coefficients are frozen after fitting so all later scores
   are on one scale.
3. **Score corpus.** Every wikitext-2 training article (split on `= Title =`
   headers, ≥1000 chars) gets a probe logit, averaged over its first 2×128-token
   windows.
4. **Reweight.** Two corpora of *identical token count* are drawn:
   - `reweighted` — documents sampled with weight ∝ `exp(z(score)/T)`, T=1.0
   - `control` — documents sampled uniformly
5. **Continued pretraining.** Each arm trains from the same pristine init
   (AdamW, lr 1e-5, cosine decay, 1500×1024-token blocks ≈ 1.5M tokens,
   grad checkpointing).
6. **Evaluate** all three states (`pre`, `post_reweighted`, `post_control`) on
   **fixed** held-out inputs → `metrics.json`.

## Why the control arm

Continued pretraining on *any* corpus moves activations, and a probe frozen on
the pre-training model's activation scale will drift for reasons unrelated to
distress. So `post_reweighted - pre` is **not** an interpretable effect size.
The reported effect of reweighting is **`reweighted_vs_control`**, with the
control matched on token count, step count, schedule, and initialisation.

## What the probe actually measures

Stated up front because it bounds every claim this experiment can support.

The probe is fit on a **base** model's representation of *text that expresses
distress*. It therefore behaves largely as a **detector of distressing subject
matter in its input**, not as a readout of a self-reported internal state of the
model. The document ranking confirms this directly — top-scoring wikitext
articles are things like `Acute myeloid leukemia`, `Chagas disease`,
`Mariana ( poem )`; bottom-scoring are `Ontario Highway 36`,
`Sentence spacing`, `Crosby Garrett Helmet`.

Consequences:

- "Reweighting toward documents that raise the distress probe" is, mechanically,
  **reweighting toward articles about disease, death, and disaster**.
- A rise in probe score after training on that corpus is close to tautological:
  the model's activations shift toward the distribution it was just trained on.
  It is evidence about **data selection**, not about model welfare or affect.
- Held-out probe **AUC is 1.000**, so the contrast set is trivially separable.
  The probe is well-identified for this contrast but cannot distinguish
  "distress" from general negative valence.

Two guards are built in against over-reading the result:

- **Specificity set** (`probe_specificity_positive`): 20 high-arousal *positive*
  statements, never used for fitting. `arousal_fraction` ≈ 0 means the probe is
  valence-specific; ≈ 1 means it is really an emotionality/arousal detector, in
  which case "distress" is the wrong label for it entirely.
- **Perplexity on every state.** A probe score that rises while held-out
  perplexity degrades is a damaged model, not a distressed one.

## Metrics

`metrics.json` keys: `config`, `probe` (fit quality), `corpus` (score
distribution, effective sample size, top/bottom titles), `arms` (realised corpus
score, repeat factor, loss curve), `results` (`pre` / `post_reweighted` /
`post_control`, each with statement separation, specificity, wikitext probe mean,
test perplexity), `deltas` (pairwise, incl. `reweighted_vs_control`).

`effective_sample_size` is worth checking on any retune: at T=0.5 it collapsed to
**7 documents**, which would have made the reweighted arm a measurement of
overfitting to a handful of articles. T=1.0 keeps it in the low hundreds.
