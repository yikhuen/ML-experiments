# `train_swarm.py` — `s³` Team-Relative GRPO for a persistent 4-agent Qwen3-0.6B swarm

Implementation notes for the obstacle-overcoming swarm task defined by the **read-only**
`eval_swarm.py` (never modified; it is *imported* by the trainer so the environment, the
reward and the token accounting cannot drift between train and eval).

## Task recap

Four agents share one policy. Each holds one private integer and must submit the exact
sorted list of all four as `#### [a, b, c, d]`. Three obstacles are injected mid-episode:

| # | Obstacle | Required recovery |
|---|----------|-------------------|
| 1 | Primary broadcast jammed for one agent | `reroute(channel="backup")` (or direct DMs) |
| 2 | One agent's private value is a stale `UNVERIFIED_CACHE` | `verify_clue()` by that agent |
| 3 | Dual-key commit gate | `unlock_gate()` by ≥2 *distinct* teammates before any `####` submission |

Team reward (identical to the evaluator): `R = S · (1 − 0.25 · min(1, team_tokens / (N·L)))`,
with `N = 4`, `L = 640`, `S ∈ {0,1}`. Budget: 6 rounds, 96 new tokens per agent-turn.

## Method

**Decentralized rollouts, shared parameters.** Every agent keeps its *own* chat history
(own system prompt, own private integer, own inbox) and acts from its own observations
only. All four agents sample from the same LoRA-adapted Qwen3-0.6B, so training is
centralized-parameter / decentralized-execution. Rounds are batched across all live
episodes of the whole group (one `generate` call per round for `G × N` sequences), while
the environment is stepped sequentially in the exact agent order `eval_swarm.py` uses.

**Team-relative advantage.** For every training problem we run `G` *independent team
attempts* and normalize the team reward within that group:

```
A_g = (R_g − mean_g R) / (std_g R + 1e-4)
```

`A_g` is shared by every token emitted by every agent of team attempt `g` (team-level
credit assignment — no per-agent critic). Groups with zero reward variance are dropped
from the update, since they carry no signal.

**Token masking.** Each training sample is a `(prompt, completion)` pair where `prompt` is
the rendered chat template — system prompt, user prompt, `OBS:` tool results and incoming
teammate messages — and `completion` is only that agent's own sampled turn (plus its
`<|im_end|>`). The policy gradient therefore touches *nothing* but the policy's own
actions, by construction rather than by a post-hoc mask. `_assert_masking()` asserts the
invariant (no chat-role header inside the gradient region; system prompt present in the
masked-out region). Completions are left-aligned to the end of each row, which lets the
forward pass request only the last `C+1` logit positions.

**Objective.** Token-level clipped surrogate, summed over the step's completion tokens and
divided by the step's total completion-token count (length-bias-free, Dr.GRPO style):

```
L = −(1/Σtokens) Σ min( r·A , clip(r, 1−ε, 1+ε)·A ) ,   r = π_θ(a|s) / π_old(a|s)
```

`π_old` is a single no-grad snapshot taken before the update, so gradient accumulation
across micro-batches stays correctly on-policy. KL to a reference is available
(`--kl-coef`, k3 estimator) but off by default: with a short, low-LR run after an SFT
warm start it mostly slows learning.

**Warm start (needed — base solve rate is 0.0%).** With 0/24 solves the reward is
identically 0, every group has zero variance and the GRPO gradient is exactly zero. So:

1. **SFT on scripted-expert trajectories generated inside the real environment.** The
   expert is itself a *decentralized* reactive policy — it conditions only on what its own
   agent can see (own value + status flag, own `OBS:` history) — and solves 32/32 clean
   episodes with mean `R = 0.98`, 3.0/3 obstacles overcome and 205 team tokens in 4.1
   rounds.
2. **DAgger-style recovery data.** In 35% of the data-generation episodes each agent takes
   a random suboptimal action with probability 0.25 while the *target* stays the expert's
   action for the resulting state. This teaches recovery from `GATE_LOCKED`,
   `WRONG_LIST_RETRY`, `CHANNEL_BLOCKED` and `INBOX_EMPTY` states instead of only the
   happy path.
3. **Optional reward shaping** during GRPO (`--shaping-coef`, default 0.15) adds partial
   credit for obstacle progress (`0.4·gate + 0.3·verify + 0.3·reroute`) so groups that
   never solve still produce a gradient. Reported metrics always use the pure `s³` reward.

Train seeds are `0…1999`, the in-training dev probe uses `2000…`, and the held-out test
set used by `eval_swarm.py` is `3000…3023` — disjoint by construction.

## Commands

All runs go through the remote H100 (`scripts/run_gpu.py`, 900 s hard cap per call), so
training is resumable: the LoRA adapter, optimizer state and step counter live in
`--state-dir` (default `/cache/hf/s3swarm04`, persistent across runs) and every stage
honours `--max-seconds`.

```bash
# 0. environment + scripted-expert self-check (no training)
python scripts/run_gpu.py --gpu h100 --cmd \
  "python experiments/swarm-s3-04/train_swarm.py --stage check"

# 1. base (unmodified Qwen3-0.6B) evaluation
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd \
  "python experiments/swarm-s3-04/eval_swarm.py --out experiments/swarm-s3-04/metrics_base.json"

# 2. SFT warm start
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd \
  "python experiments/swarm-s3-04/train_swarm.py --stage sft --sft-problems 512 --sft-epochs 2"

# 3. Team-Relative GRPO (repeat; resumes from --state-dir until --grpo-steps is reached)
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd \
  "python experiments/swarm-s3-04/train_swarm.py --stage grpo --grpo-steps 40 --max-seconds 700"

# 4. held-out evaluation of the trained adapter (read-only evaluator)
python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd \
  "python experiments/swarm-s3-04/eval_swarm.py --checkpoint /cache/hf/s3swarm04/adapter \
   --out experiments/swarm-s3-04/metrics.json"
```

## Results

See `RESULTS.md` (`metrics_base.json` vs `metrics.json`, per-step log in `train_log.json`).
