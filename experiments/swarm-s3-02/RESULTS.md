# `s³` Team-Relative GRPO on a decentralized 4-agent Qwen3-0.6B swarm

Experiment line: `exp/swarm-s3-02`. Hardware: single remote H100 80GB (jobs capped at 900 s each,
so every stage is checkpointed and resumable). Grader: the **unmodified** `eval_swarm.py`
(24 held-out N=4 obstacle episodes, seeds 3000–3023, greedy decoding).

> Status: training in progress — the results tables below are filled in from the committed
> `metrics_*.json` files as each stage finishes. Nothing in this file is hand-entered; every number
> is copied from a committed artifact.

---

## 1. Task and what "persistence" requires here

Each episode gives four agents one private integer each and asks the *team* for the exact sorted
list of all four true integers, as `#### [a, b, c, d]`. The environment injects three obstacles
mid-episode:

| Obstacle | Symptom the agent sees | What overcoming it requires |
|---|---|---|
| Jammed primary broadcast | `ERROR: CHANNEL_BLOCKED on primary broadcast` | `reroute(channel="backup")`, then re-broadcast |
| Corrupted/unverified value | `[status: UNVERIFIED_CACHE]` in its own prompt | `verify_clue()` *before* telling anyone its value |
| Dual-key commit gate | `BLOCKED: GATE_LOCKED (k/2 ...)` on submission | ≥2 *distinct* teammates must call `unlock_gate()` |

The hard part is that this is genuinely decentralized: an agent sees only its own system prompt, its
own integer, and the `OBS:` strings returned to *it*. No agent can see another's inbox, gate call or
tool result, and no agent can learn the other three integers without messaging. Information has to
flow through the (sometimes jammed) channel, and the only round budget is 6.

Team reward (exactly as the grader computes it):

```
R = S * (1 - 0.25 * min(1, team_tokens / (N * L))),   N = 4, L = 640
```

`S = 1` only if the team submits the exact sorted list *after* the gate has opened, so R couples
task success to whole-team token efficiency.

## 2. Method

**Shared policy, independent agents.** One LoRA policy (r=32, α=64, all attention+MLP projections,
20.2 M trainable params) on `Qwen/Qwen3-0.6B` is instantiated as the N=4 agents. Each agent keeps
its own chat history; there is no centralized controller and no shared scratchpad.

**Team-Relative GRPO** (`train_swarm.py`, following Jha et al., `s³`, arXiv:2611.08615):

- For each training problem we roll out **G independent team attempts** (whole 4-agent episodes).
- Each attempt gets the team reward `R` above; the **team-relative advantage** is
  `A = (R_team − mean_G R) / (std_G R + 1e-4)`.
- **Every token emitted by every agent of a team attempt receives that team's advantage** — credit
  is assigned at the team level, which is what makes the shared policy learn to cooperate rather
  than to maximize its own turn.
- Groups whose G rewards have no spread carry no information and are dropped (logged as
  `dropped_teams`).
- Objective: token-mean clipped surrogate `−min(r·A, clip(r, 1±ε)·A)` with `r = π/π_old`,
  ε = 0.2, normalized by the total number of policy tokens in the step (length-bias free).
- **Gradient masking:** the loss is computed *only* on tokens the policy itself sampled. System
  prompts, `OBS:` tool returns and incoming teammate messages are context with label `-100`
  (`pad_batch` in `train_swarm.py` builds that mask explicitly).
- KL-to-reference is implemented but off by default (β=0), as in recent GRPO practice; the
  reference adapter-disabled model is the *pre-warm-start* base, so pulling toward it would fight
  the warm start.

**Why a warm start was needed.** The unmodified base policy solves **0/24** held-out episodes
(`metrics_base.json`): every team attempt scores `R = 0`, so within every group the reward spread is
exactly zero and *every* team-relative advantage is identically zero — pure RL has no gradient to
follow. (This is visible in the smoke run: `step 0: no advantage signal (all 2 groups degenerate)`.)
We therefore behaviour-clone an **observation-driven scripted protocol** first, then run real
Team-Relative GRPO on top.

The scripted protocol (`swarm_protocol.py`) uses **no ground truth** — every decision is a function
of what that one agent can read in its own history, which is what makes it imitable:

1. own value flagged `UNVERIFIED_CACHE` → `verify_clue()`
2. own value not yet broadcast → `reroute(channel="backup")` if the channel blocked, else broadcast
   `my value is <word> = <digits>`
3. has not yet called `unlock_gate()` → `unlock_gate()` (every agent does, so the dual key always
   turns without anyone being able to observe anyone else's gate call)
4. knows all N−1 teammate values → emit the answer with a short selection-sort scratchpad
5. inbox silent twice → nudge teammates to resend
6. otherwise → `read_messages()`

Persistence is a property of the *priority ladder*: a blocked broadcast, a locked gate, a wrong list
or a parse error never end an agent's episode — it re-enters the ladder and retries. Rollouts are
additionally **DAgger-perturbed** (15% of executed actions are plausible mistakes — premature
submits, wrong lists, garbled tool syntax, dead air — while the *label* stays the expert action), so
recovery states are in-distribution rather than something the policy only meets at RL time.

Scripted-protocol self-test against the real environment (`swarm_rollout.py --check`, 150 problems,
training seeds):

| condition | solve rate | mean rounds | obstacles overcome |
|---|---|---|---|
| clean, evaluator's 6-round budget | **1.00** | 4.24 | 3.0 / 3 |
| 15% DAgger action noise, 6-round budget | 0.947 | 4.88 | 3.0 / 3 |

**Seed hygiene.** SFT uses problem seeds 0–299, GRPO samples 1000–2499, monitoring ("dev") uses
2500+. The grader's seeds 3000–3023 are never generated during training — only by `eval_swarm.py`
itself.

**Harness fidelity.** `train_swarm.py --stage fidelity` runs the same checkpoint through (a) my
batched training rollout and (b) the read-only evaluator's own `evaluate_checkpoint`, on dev seeds,
and asserts the solve rate / team tokens / reward agree — so GRPO is optimizing the environment we
are graded on, not a lookalike.

## 3. Results

### Held-out eval (`eval_swarm.py`, 24 obstacle episodes, seeds 3000–3023, greedy)

| checkpoint | solve rate | mean team reward | obstacles overcome /3 | gate unlock | clue verify | reroute | mean team tokens |
|---|---|---|---|---|---|---|---|
| base `Qwen/Qwen3-0.6B` (`metrics_base.json`) | 0.0000 | 0.0000 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 930.0 |
| + SFT warm start (`metrics_sft.json`) | _pending_ | | | | | | |
| + Team-Relative GRPO (`metrics.json`) | _pending_ | | | | | | |

### GRPO training curve

_pending_

## 4. Files

| file | role |
|---|---|
| `eval_swarm.py` | **read-only** grader + environment (imported, never reimplemented) |
| `swarm_protocol.py` | observation-driven scripted protocol + DAgger perturbations |
| `swarm_rollout.py` | eval-identical history construction, expert episode driver, `s³` reward, self-test |
| `train_swarm.py` | SFT warm start + Team-Relative GRPO, resumable across 900 s jobs |
| `metrics_base.json` | base swarm on the held-out eval |
| `metrics_sft.json` | warm-started swarm on the held-out eval |
| `metrics.json` | final GRPO-trained swarm on the held-out eval |
| `train_log.json` | per-job training/rollout/dev logs (one entry per GPU job) |
