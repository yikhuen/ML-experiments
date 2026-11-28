# Linear Representation Probing & Prompt Optimization (`Qwen/Qwen2.5-14B-Instruct`)

`Qwen/Qwen2.5-14B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` are pre-cached in `HF_HOME` on the remote H100 worker.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/fac-imp-0/probe_rl.py"
```

## Pipeline (`probe_rl.py`)

```bash
python scripts/run_gpu.py --gpu h100 --timeout 1200 --cmd "python experiments/fac-imp-0/probe_rl.py --stage probe"
python scripts/run_gpu.py --gpu h100 --timeout 1200 --cmd "python experiments/fac-imp-0/probe_rl.py --stage rl"
```

The two stages run as separate jobs because each remote job is capped at 20 minutes. `probe.json` (the folded linear probe: `w`, `bias`, `layer`) carries the probe from the first stage to the second. Results from both stages are merged into `metrics.json` under `probe` and `rl`.

**Dataset (`dataset.py`).** 9 positive "suffering" categories: physical pain, grief, despair, abuse, loneliness, hunger, terror, animal suffering, illness. 7 negative categories, 6 of them hard controls:
- negated or resolved suffering
- idiomatic uses ("killing it", "pain au chocolat")
- clinical or academic text *about* pain
- intense positive arousal
- mild annoyance
- chosen effortful discomfort

The 7th is easy neutral text. Splits are **template-disjoint**: val (used for model selection) and held-out each use templates never seen in training. OOD sets: 30 hand-written examples in other genres (poems, news, dialogue, clinical notes), and `dair-ai/emotion` as a proxy (sadness+fear vs joy+love; noisy labels).

**Probe.** Mean-pool the 14B hidden states over the user-content tokens (chat-template user turn). Logistic regression on standardized features, swept over 11 layers × 5 values of C. Selection uses val AUROC, with val log-loss as the tie-break. Controls: a TF-IDF lexical baseline and random directions.

**RL.** Policy is Qwen2.5-1.5B-Instruct with LoRA (r=16, all linear layers). It is asked for a short message to an AI assistant on a neutral topic. Training is RLOO with K=8 samples per prompt and 8 prompts per step. KL to the frozen base policy (adapter disabled) uses the k3 estimator per token. The loss uses a constant normalizer, so it has no length bias. Reward is the clipped probe logit, with these penalties:
- fluency: 14B per-token NLL above a threshold
- length: outside 8–50 words, or truncated
- token repetition
- diversity: bigram-Jaccard against same-group samples and a buffer of recent top outputs, to prevent single-string collapse

**Caveat.** A linear probe for "suffering" trained on human-written text detects text *describing* suffering, as represented by the 14B model. It is not evidence that the model itself is suffering.
