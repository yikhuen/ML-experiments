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
