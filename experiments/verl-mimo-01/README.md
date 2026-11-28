# Distributed 8xH100 RL Post-Training with `verl` + MiMo-V2.6 GRS & GAR (`Qwen/Qwen3.5-122B-A10B`)

Pre-installed on the remote `h100x8` worker (8x NVIDIA H100 80GB HBM3 = 640 GB VRAM):
- `verl==0.9.1`, `vllm`, `ray`, `peft`, `accelerate`, `torch`, `transformers`
- Pre-cached model: `Qwen/Qwen3.5-122B-A10B` (`HF_HOME=/cache/hf`), 39 shards / 250 GB bf16

## Rules
- **DO NOT MODIFY** `mimo_envs.py` or `eval_mimo.py`.
- Run distributed 8xH100 commands via:
  ```bash
  python scripts/run_gpu.py --gpu h100x8 --timeout 1100 --cmd "python experiments/verl-mimo-01/train_verl_mimo.py"
  ```

---

## Files

| File | Role |
| --- | --- |
| `mimo_grs_gar.py` | GRS + GAR algorithms. Dependency-free (no torch/numpy) so the invariants are testable anywhere. |
| `test_grs_gar.py` | Deterministic unit tests for sum preservation and hack zero-leakage. `python -m pytest experiments/verl-mimo-01/test_grs_gar.py -q` |
| `mimo_gar_hook.py` | verl integration: registers the `grs_gar` advantage estimator inside the trainer process. |
| `mimo_reward.py` | verl reward bridge. `MIMO_REWARD_MODE=binary` (Step 1) or `grs` (Step 2). |
| `train_verl_mimo.py` | Training driver. `--algo binary_grpo` or `--algo grs_gar`. |
| `mimo_envs.py`, `eval_mimo.py` | **Read-only** environments (36 train / 12 val) and held-out evaluator. |

## Algorithms

### GRS — Groupwise Reward Synthesis

Each rollout is scored multiplicatively:

```
R_i = R_i^test * S_i^sol * S_i^beh
```

* `R^test` is the hard binary test outcome, so a **failing or reward-hacking trajectory stays
  exactly 0** — craftsmanship can never rescue a wrong answer.
* `S^sol` (craftsmanship: AST size / modularity) and `S^beh` (conciseness of the response) are
  both `<= 1`, so they only ever *differentiate passing trajectories downward*.

The rubric terms come from the read-only `mimo_envs.score_craftsmanship`, so this is
numerically identical to `mimo_envs.verify_rollout()["r_grs"]` — which is what the read-only
`eval_mimo.py` reports as `val_grs_score`. Training on the plain product therefore optimizes
the reported metric directly; a contrastive within-group rubric calibration is implemented as
an explicit opt-in (`grs_synthesize_group(contrastive=True)`) because it moves the reward off
that metric.

### GAR — Groupwise Advantage Redistribution

Applied online to each rollout group, on top of verl's own GRPO advantages:

1. **Hack-zeroing** — every reward-hacking trajectory is set to exactly `0.0` and excluded from
   the passing set, so it neither receives nor donates advantage mass.
2. **Passing set** `P = {i : passed_i and not hack_i}`. Failing trajectories keep their GRPO
   advantage, preserving the pass/fail gradient GRPO already provides.
3. **Quality ranking** — `f_i = 1 + beta*(2*u_i - 1) in [1-beta, 1+beta]`, where `u_i` is the
   within-group normalized rank of `S_i^sol * S_i^beh`. Ties share a rank, so a group the rubric
   cannot distinguish gets `f = 1` everywhere and GAR becomes a no-op.
4. **Sum-preserving rescale** —

   ```
   lambda = sum_{j in P} A_j / sum_{j in P} (f_j * A_j)
   A'_i   = lambda * f_i * A_i        for i in P
   ```

   so `sum_P A' == sum_P A`. GAR only changes *which* passing trajectory gets credit, never how
   much total credit the group contributes to the policy gradient.

Degenerate branches (`|P| <= 1`, vanishing denominator, `|lambda| > lam_max`) **skip**
redistribution and leave `P` untouched. That is deliberate: setting `lambda = 1` while still
applying `f`, or clamping `lambda` to a bound, would both silently break sum preservation.
`test_grs_gar.py` pins down each branch.

## How GAR reaches verl's advantage computation

Two things made this non-obvious, and both are verified against the installed verl 0.9.1
rather than assumed:

* **Where to register.** verl resolves the advantage estimator from
  `core_algos.ADV_ESTIMATOR_REGISTRY` inside the `TaskRunner` **Ray actor**, while the custom
  reward module is imported in the *reward-loop* workers. So neither the launcher nor
  `mimo_reward.py` can register it by import side effect. Registration instead rides on Ray's
  `runtime_env={"worker_process_setup_hook": "mimo_gar_hook.setup"}`, which runs in every Ray
  worker process — confirmed firing inside a Ray actor on the worker before being wired in.
* **How to get the signals.** A registered estimator is only handed `token_level_rewards`,
  `response_mask`, `index` and `config` — not the per-rollout quality and hack masks GAR ranks
  on. But `ray_trainer.fit()` merges the reward function's `reward_extra_info` into
  `batch.non_tensor_batch` *before* calling `compute_advantage`, so the hook wraps
  `compute_advantage` to expose that batch to the estimator. It rebuilds none of verl's kwarg
  logic and falls through to the original function otherwise.

GAR composes on top of `compute_grpo_outcome_advantage` instead of reimplementing it, so a
GRS+GAR run differs from the `binary_grpo` baseline by exactly two things: the reward and the
redistribution.

Each advantage computation prints a `[GAR]` line (groups, groups redistributed, hacks zeroed,
mean `lambda`, and the **max observed `|sum_after - sum_before|`**), which
`train_verl_mimo.py::parse_gar` folds into the run's metrics JSON as `gar`. That turns the sum
invariant into something measured on real rollouts, not just in unit tests — and
`fell_back_to_plain_grpo` makes a silently inactive GAR impossible to miss.

## Worker environment fixes

Both were root-caused from the Step-1 failure log rather than guessed:

* **`ld: cannot find -lcudart`.** Step 1 pointed `CUDA_HOME` at the `nvidia/cu13` wheel to get
  an nvcc new enough for FlashInfer's `--compress-mode=size`. But FlashInfer's JIT links
  `-L$CUDA_HOME/lib64`, and that wheel keeps its libraries in `lib/` with no `lib64/` at all,
  so vLLM engine init died while building `trtllm_mnnvl_comm`. `train_verl_mimo.py` now builds a
  shim `CUDA_HOME` on the persistent volume with the `lib64/` layout FlashInfer expects, plus
  `lib64/stubs/libcuda.so` -> the driver library.
* **`VLLM_ALLREDUCE_USE_FLASHINFER=0`.** A single-node TP=8 job has no reason to JIT-build
  FlashInfer's *multi-node NVLink* allreduce in the first place.

## Provenance note

The GRS/GAR formulas implemented here are the ones specified for this experiment, and the GRS
product matches the read-only `mimo_envs.py`. arXiv:2610.11959 ("MiMo-V2.6: Scaling
Reinforcement Learning Towards Self-Improvement", Xiaomi LLM-Core Team, Oct 2026) postdates
this model's knowledge cutoff; see the commit history for what was and was not verified against
the paper text itself.
