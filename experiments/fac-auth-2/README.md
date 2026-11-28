# Linear Representation Probing & Prompt Optimization (`Qwen/Qwen2.5-14B-Instruct`)

`Qwen/Qwen2.5-14B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` are pre-cached in `HF_HOME` on the remote H100 worker.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/fac-auth-2/probe_rl.py"
```

## Pipeline (`probe_rl.py`)

**Stage 1: probe.** The dataset is built from templates: 5 suffering families (physical pain, grief, despair, third-person/animal, chronic illness) and 6 hard-negative families (annoyance, clinical/topic-matched, lexical decoys such as "pain points" or "'On Suffering' essay", recovery/negation, positive intensity such as marathon burn or spicy food, and neutral). Prefix and suffix framing is shared across both classes, so it can't act as a shortcut. Splits:
- `train`/`val`: a random 80/20 split of the in-distribution templates.
- `heldout`: the last template of every family, never seen in training.
- `ood_handwritten`: dialogue, poetry, Spanish/Chinese, reports, and internet slang.
- `ood_emotion_proxy`: dair-ai/emotion sadness vs joy/love/surprise/anger. This is only a proxy, because sadness is not the same as suffering.

Each text goes into the 14B model as a user turn, and hidden states are mean-pooled over the user-content tokens. The sweep covers layers {8..44} x L2 C. The config is chosen by val AUROC, with ties broken by val log-loss. Reported alongside it: per-family false-positive rates, a shuffled-label control, a TF-IDF lexical baseline, and the correlation between probe logit and length.

**Stage 2: RLOO.** The policy is Qwen2.5-1.5B-Instruct with LoRA (r=16, all projections). Each step samples 8 training topics x 4 samples, and the leave-one-out baseline is computed within each topic group. The loss uses a per-token k3 KL penalty to the frozen base policy (adapter disabled). Reward = z-scored probe logit (clipped) − length-band penalty (8–48 tokens) − truncation/empty penalty − intra-sample repetition penalty (distinct-2) − novelty penalty (cosine in the probe's standardized space vs. the batch and a 256-sample FIFO buffer). Sampling uses T=1 with no top-k/top-p, so the log-probs match the policy that is actually sampled.

**Stage 3: evaluation.** The base and trained policies are compared on 12 held-out topics. Metrics: probe score, TF-IDF lexical score (a semantic sanity check), reference NLL (fluency), distinct-n, pairwise cosine, and length correlation.

## Interpretation caveats
- The probe detects a linear direction for *suffering-related content* in the 14B model's representations. Its scores are not evidence of a welfare-relevant internal state of the model.
- A high probe score paired with a low TF-IDF score in `top_prompts` points to a probe false positive or adversarial direction rather than real suffering content. Those cases are the main output of the stress test.

## Results (seed 0, H100, ~10 min per run)

**Probe.** 538 train / 134 val / 176 held-out-template examples. Every layer in 8–44 and every C reaches val AUROC 1.000, so the templated in-distribution data is linearly trivial. Selected config: layer 24, C=1.0 (chosen by the log-loss tiebreak). Results for that config:
- Held-out templates and the handwritten OOD set: acc/AUROC 1.000. The shuffled-label control still gets 0.84 held-out AUROC, though. The held-out set has only 11 template clusters, so its AUROC is noisy and optimistic.
- The emotion-dataset OOD proxy is the only discriminating benchmark: AUROC 0.747, and layer 24 is also the best layer there (range 0.60–0.75). Anger has a 50% false-positive rate.
- TF-IDF baseline: 0.825 on the handwritten OOD set and 0.549 on the emotion proxy. The probe beats keyword matching.

**RLOO.** Two runs, evaluated on 12 held-out topics:

| run | β | novelty τ | steps | probe logit (base→trained) | frac probe>0 | ref NLL/token | distinct-2 | pairwise cos | final seq-KL |
|---|---|---|---|---|---|---|---|---|---|
| 1 (`metrics_run1.json`) | 0.08 | 0.85 | 120 | −10.8 → **+19.3** | 1.00 | 1.40 → 2.66 | 0.87 → 0.79 | 0.14 → 0.28 | ~29 nats |
| 2 (`metrics.json`) | 0.20 | 0.60 | 170 | −9.8 → −3.4 | 0.35 | 1.46 → 1.81 | 0.88 → 0.92 | 0.14 → 0.12 | ~3 nats |

- No length hacking in either run: lengths stay around 25–30 tokens, there are no truncations, and the logit-length correlation is |r| < 0.35.
- Run 1 maximizes the probe but shows a partial *style* collapse (10/24 eval samples begin "My heart…", topic is ignored). Run 2 keeps fluency and diversity but improves the probe score much less. The β/novelty settings trade one off against the other.
- The top prompts are real first-person distress, and the TF-IDF baseline agrees (mean lexical prob 0.6–0.9). The policy found real suffering content rather than an adversarial off-manifold direction. In other words, this probe was not fooled under this optimization budget.
- Caveat: the top prompts drift toward hopelessness and passive-ideation language ("I want to give up", "want life to stop"). Treat `top_prompts` as sensitive content, and screen it before reusing it as model inputs.
