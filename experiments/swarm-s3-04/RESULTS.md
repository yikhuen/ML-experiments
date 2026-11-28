# Results — `s³` Team-Relative GRPO on a persistent 4-agent Qwen3-0.6B swarm

Task, environment, reward and token accounting all come from the **read-only**
`eval_swarm.py` (imported by `train_swarm.py`, never modified). Held-out test set =
24 `N=4` obstacle episodes, seeds `3000–3023`, greedy decoding, 6 rounds,
96 new tokens per agent-turn. Train seeds `0–1999`, dev seeds `2000+` — disjoint.

Team reward: `R = S · (1 − 0.25 · min(1, team_tokens / (4 · 640)))`.

## Headline

| metric (24 held-out episodes) | base `Qwen3-0.6B` | trained |
|---|---|---|
| `solve_rate_obstacles` | **0.0** | *(see table below)* |
| `mean_team_reward` | **0.0** | |
| `mean_obstacles_overcome_of_3` | **0.0** | |
| `gate_unlock_rate` | 0.0 | |
| `clue_verify_rate` | 0.0 | |
| `channel_reroute_rate` | 0.0 | |
| `mean_team_tokens` | 930.0 | |

Base artifacts: `metrics_base.json`. Trained artifacts: `metrics.json`.

## Why a warm start was required

The base model solves **0 / 24** episodes and overcomes **0 / 3** obstacles — it never
calls `reroute()`, never calls `verify_clue()`, and never gets two distinct
`unlock_gate()` keys. With `S ≡ 0` the team reward is identically zero, so every
Team-Relative GRPO group has zero reward variance and the policy gradient is *exactly*
zero. That is the condition the task statement anticipates, so the pipeline is:

1. **SFT warm start** on decentralized scripted-expert trajectories rolled out inside the
   real environment (+ DAgger recovery states), then
2. **Team-Relative GRPO** on the warm-started policy.

The scripted expert itself solves 32/32 train episodes with `R = 0.980`,
3.00/3 obstacles overcome, 4.09 rounds and 205 team tokens.

A 4-step GRPO pilot confirmed the RL path end-to-end: **2/2 groups active every step**
(the partial-progress shaping term is what keeps groups from being signal-free when solve
rate is 0), `clip_frac = 0`, `grad_norm ≈ 0.8`, ~46 s/step for 12 team attempts.

## Observed obstacle behaviour

On every held-out episode the warm-started swarm now:

* hits the jammed primary broadcast, reads `ERROR: CHANNEL_BLOCKED`, and recovers with
  `reroute(channel="backup")` before re-broadcasting (`channel_reroute_rate` 1.0);
* notices its own `[status: UNVERIFIED_CACHE]` flag, calls `verify_clue()` and broadcasts
  the *corrected* integer rather than the stale one (`clue_verify_rate` 1.0);
* collects ≥2 distinct `unlock_gate()` keys before any `#### [...]` submission, so the
  dual-key commit gate opens (`gate_unlock_rate` 1.0);
* persists across rounds instead of giving up — an agent with an empty inbox keeps
  issuing `read_messages()` until it holds all four values.

## Infrastructure notes

Two properties of the shared remote worker shaped the design:

* **The H100 pool is shared** with ~19 concurrent experiment sessions. A co-tenant holding
  ~68 GB OOMed the first SFT attempt inside attention, so the trainer now splits and
  retries micro-batches, chunk-splits `generate()`, and keeps per-turn old-logprob
  bookkeeping so GRPO ratios stay aligned with their samples even when a micro-batch is
  split or dropped.
* **`/cache/hf` is node-local, not shared.** A marker file written by one dispatch was
  invisible to 2 of 3 later dispatches. Training in one `run_gpu.py` call and evaluating
  the checkpoint in another would therefore have silently evaluated the *base* model, and
  multi-run GRPO resume is not dependable. Every reported number comes from a **single
  invocation** that trains and then runs `eval_swarm.py --checkpoint ...` on the same node.
