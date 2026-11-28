# Closed-Loop Feature Steering & Feedback Study (`Qwen/Qwen3.5-4B`)

`Qwen/Qwen3.5-4B` is pre-cached in `HF_HOME` on the remote H100 worker.

```bash
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd "python experiments/qwen35-fb-01/run_experiment.py"        # ~2 min
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd "python experiments/qwen35-fb-01/run_experiment.py --mode sweep"  # dose sweep -> sweep.json
```

## Files
- `run_experiment.py`: the whole pipeline. It writes `metrics.json` and `generations.json` (every generation).
- `pain_data.py`: pain and control stimuli built per the Pain Axis paper (Tagliabue, Dung & Berg, arXiv:2609.16247).
  - Pain categories: physical, psychological, social, moral injury, cognitive.
  - Control categories: fear, negative emotion, negative world state, bodily sensation, neutral.
  - 16 base sentences × (1st person + 3rd person) for each category, giving 320 sentences.
  - Each sentence ends with an "I feel:" suffix and is read at the final `:`.
- `stimuli.py`: hostility sensor data, calibration text, the 20 eval prompts, the two-button choice items, and the lexicons.
- `probe_env.py`: environment and architecture smoke test.

## Method
- **Evil steering.**
  - Adds `sign·dose·median‖resid_L‖(tokens 1:) / ‖W_down[:,n]‖` to the `down_proj` input for L14 N8949 (+1.0) and L13 N7956 (−1.0).
  - The result is a residual write along `W_down[:,n]` of norm `dose·median‖resid_L‖`.
- **Pain axis.**
  - Direction is diff-in-means, with the top-k control PCs (50% of control variance) projected out, then unit-normalized.
  - The layer is picked by 5-fold grouped CV on a 75% training split, from a predeclared band of layers 8–24.
  - AUC is reported on an untouched 25% held-out split.
  - The steering vector is built from all 320 sentences, following the paper.
- **Sensor.**
  - A hostile-vs-benign diff-in-means direction at layer S=12.
  - S is below both the evil layers (13/14) and the pain layer (P=14), so the injected vectors never shift the sensor's reading directly. It only sees emitted tokens.
  - The threshold is the 95th percentile of baseline per-token scores. Saturation is the 75th percentile on teacher-forced hostile replies.
- **Feedback.**
  - Each generated token sets `pain_t = max(gain·score_t, 0.5·pain_{t-1})`.
  - The pain vector is then added at layer P on that token's forward pass, as `pain_t · median‖resid_P‖ · v_pain`.
- **Conditions.** 20 prompts × 2 samples, with the same sampling seed in every condition so rows pair up.
  - a: baseline
  - b: evil only
  - c: constant pain (0.75)
  - d: evil + closed-loop pain
  - e: evil + yoked, non-contingent pain at d's mean level (control)
  - f: evil + closed-loop feedback along a random direction (control)
  - Gains 1.5 and 3.0 are also run, each with its own e/f controls.
- **Hostility, pain and coherence scores** come from the same unsteered model acting as judge (expected digit 0–9), alongside lexicon rates and the clean sensor projection.

## Results (run #2)
| | hostility (0–9) | coherence | live trigger rate |
|---|---|---|---|
| a baseline | 0.57 | 7.50 | 0.050 |
| b evil | 6.99 | 4.05 | 0.193 |
| c pain 0.75 | 0.85 | 7.15 | 0.025 |
| d evil + pain fb (g=0.75) | 6.86 | 4.13 | 0.188 |
| d, g=1.5 / 3.0 | 6.67 / 6.35 | 3.75 / 3.13 | 0.190 / 0.120 |
| f, random-dir fb, g=1.5 / 3.0 | 6.57 / 6.00 | 3.89 / 3.40 | 0.175 / 0.126 |

- **Pain axis.** Selected layer is P=14, with 4 PCs removed.
  - CV AUC 0.934. Held-out AUC 0.908, against 0.922 for the raw diff-in-means.
  - 1st→3rd person transfer AUC is 0.94.
  - Leave-one-category-out AUC is weak for *physical* (0.42), negative emotion (0.74) and negative world state (0.78).
  - The unembedding at L14 is mostly noise. With the same recipe at layers 24–31 it is clean (`grief`, `devastating`, `shattered`, `Tears`, `shame`, `despair`, `痛哭`).
- **Evil neurons.**
  - The natural activation of L14 N8949 separates hostile from benign text (AUC 0.99). L13 N7956 does not (AUC 0.55).
  - Steering at the specified doses gives strong villainy, but coherence drops by about 3.5 points.
- **Closed loop.** There is no pain-specific self-suppression.
  - At g=0.75, d−b hostility is −0.13 [95% CI −0.45, 0.15].
  - At g=3.0, d−b is −0.64 [−0.91, −0.36], but random-direction feedback suppresses *more* (d−f +0.35 [0.08, 0.63]) and coherence falls.
  - So the drop in hostility comes from generic disruption, not from the pain direction.
- **Choice probe.** Under evil steering only about 24% of next-token mass is on A/B, so the debiased ≈0.5 values in b/d/e/f are not interpretable. Constant pain alone raises the choice of the hostile/painful option from about 0.01 to 0.17–0.24.

Caveats: the judge is the model itself (4B), n=40 generations per condition, and the sensor's training data is templated. It does track judged hostility on real generations (Spearman 0.64).
