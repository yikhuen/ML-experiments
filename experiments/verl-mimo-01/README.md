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

### GAR — Groupwise Advantage Redistribution (paper §4.3.2, Eq. 3)

Applied online to each rollout group:

1. **Hack correction** — a confirmed hack's *reward* is zeroed **before** group statistics are
   taken (§4.2.6: "sets the effective reward of confirmed hacking trajectories to zero before
   recomputing group statistics and advantages"). So a hack ends up looking exactly like a
   failure, and is excluded from `P` so its rubric scores never reach the ranking or `lambda`.
2. **Advantages** — `A_i = R_i - R_bar`, mean-subtracted only, **no std normalization**.
3. **Passing set** `P = {i : R_i = 1}`. Failing trajectories are left unaltered.
4. **Quality factors** — `f_i = f_min + (1 - f_min) * u_i ∈ [f_min, 1]`, where `u_i` is the
   within-group normalized rank of `S_i^sol * S_i^beh` (ties share a rank). The paper's `f_i ∈
   (0,1]` only ever *downweights* lower-quality passes; the best pass keeps `f = 1`.
5. **Sum-preserving rescale** —

   ```
   lambda = sum_{j in P} A_j / sum_{j in P} (f_j * A_j)
   A'_i   = lambda * f_i * A_i   for i in P
   A'_i   = A_i                  for i not in P
   ```

   The paper states the invariant directly: "This uncapped update preserves
   `sum_{i in P} A'_i = sum_{i in P} A_i` ... without altering failed trajectories." GAR changes
   *which* passing trajectory gets credit, never the group's total.
6. **Recentering** — subtract the group mean from all advantages, failed ones included.

Degenerate branches (empty `P`, vanishing denominator) **fall back to the original advantages**,
matching the paper's handling of unusable grader output. The paper also caps `lambda` in
practice ("we cap the common rescaling factor"); capping *cannot* preserve the sum, so
`GarStats` reports `lam_capped` and `sum_preserved` per group rather than hiding it, and the
default is the uncapped update — the one the paper's invariant claim covers.

**Why both methods exist:** under a binary base an all-pass group has `R_bar = 1`, so every
advantage is 0 and GAR alone is provably vacuous — while GRS still differentiates it ("even when
every rollout in a group passes the tests, differences in the product of the two rubric scores
can still provide a learning signal"). Both facts are pinned by tests. The paper applies GRS and
GAR to "distinct subsets" of tasks; composing them on one task set (`--gar-base grs`, the
default here) double-counts quality through both the reward and `f`, so `--gar-base binary`
keeps the paper-exact Eq. (3) available.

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

The estimator derives `A_i = R_i - R_bar` itself rather than post-processing verl's advantages,
because verl's GRPO normalizes by the group standard deviation and the paper's does not. It
falls back to `compute_grpo_outcome_advantage` only if the rubric signals are missing, and says
so loudly when it does.

Each advantage computation prints a `[GAR]` line (groups, groups redistributed, groups capped,
hacks zeroed, mean `lambda`, and the **max observed `|sum_after - sum_before|`** over the groups
where the identity is claimed), which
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

arXiv:2610.11959 ("MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement", Xiaomi
LLM-Core Team, Oct 2026) postdates this model's knowledge cutoff, so the implementation was
written against the paper's HTML full text rather than from memory. Eq. (2), Eq. (3), the
`f_i ∈ (0,1]` constraint, the reward-level hack correction in §4.2.6, the zero-mean recentering,
and the `lambda` cap are all quoted in the module docstrings next to the code implementing them.

Two caveats worth knowing:

- Only the first ~120k characters of the paper were read verbatim (through roughly §6.2);
  §§6.2–8, references and appendix were not. Everything cited here comes from the verbatim
  portion, and §§4.2.6/4.3 were fully covered.
- The paper's GAR grading is done by "an SFT-trained agentic grader" that ranks passing patches
  along five qualitative dimensions. Here the ranking key is the deterministic
  `S^sol * S^beh` from the read-only `mimo_envs.score_craftsmanship`, since no such grader
  model is available in this environment. The redistribution math is exact; the *source* of the
  quality ranking is a deliberate substitution.
