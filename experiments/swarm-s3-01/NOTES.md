# Lab notes: `s³` Team-Relative GRPO on a 4-agent `Qwen/Qwen3-0.6B` swarm

Experiment line `exp/swarm-s3-01`. `eval_swarm.py` is read-only and is *imported* by
`train_swarm.py`, so the environment, the tool surface and the reward have exactly one
implementation and cannot drift between training and evaluation.

## 1. Task, as the evaluator actually defines it

`N` agents each hold one private integer written in English words. The team succeeds
(`S=1`) iff **any** agent emits the exact ascending JSON list of all `N` integers
(duplicates kept) as `#### [a, b, ...]`. Agents act through three tools, one per turn:
`message(to, text)`, `read_messages()`, `check_notifications()`. Four rounds; all `N`
agents generate in parallel each round (≤96 new tokens, greedy at eval).

Reward:

```
R = S * (1 - 0.25 * min(1, team_tokens / (N * 512)))
```

Two consequences worth stating, because they drive every design choice below:

1. **Success dominates.** The token term is capped at a 25% discount, so `S` is worth
   ~4× the entire achievable token saving. Accuracy first, compression second.
2. **The final turn is nearly free.** The evaluator counts tokens inside the per-agent
   loop and `break`s at the first agent that solves, so tokens emitted by later agents in
   the solving round are never counted. Scratch work in the submit turn is therefore paid
   at most **once per episode**, not `N` times.

## 2. Base-policy diagnosis (`probe_env.py`, `metrics_base.json`)

Base `Qwen/Qwen3-0.6B`, no training:

| | N=4 | N=6 |
|---|---|---|
| solve rate | 0.000 | 0.000 |
| mean team reward | 0.000 | 0.000 |
| mean team tokens | 262.0 | 457.9 |
| mean messages / broadcasts | 0.00 / 0.00 | 0.00 / 0.00 |

The interesting part is *why* it is exactly zero. The base model does try to cooperate —
it emits

```
message(to="all", text="I have the private integer 'fifty-five'. Let's work together to sort them.")
```

— but the environment's regex requires a literal `TOOL:` prefix. Without it every action
falls through to `IDLE`, **no information ever crosses between agents**, and no agent can
possibly know all `N` integers. Zero messages, zero solves, zero reward.

So the base failure is a *protocol* failure, not a reasoning failure. It also means the
RL signal is degenerate: all `G` team attempts tie at `R=0`, so
`A = (R - mean)/std` is `0/0` for every group and the policy gradient is identically
zero. A warm start is not a shortcut here, it is a precondition — exactly the regime the
task description flags.

## 3. The protocol we warm-start onto

Minimum round count is 3, and it is forced: a broadcast only deposits text in inboxes, an
agent must spend a turn on `read_messages()` to see it, and it can only submit on the turn
after that.

| round | every agent emits | cost |
|---|---|---|
| 1 | `TOOL: message(to="all", text="<digits>")` | 13 tok |
| 2 | `TOOL: read_messages()` | 6 tok |
| 3 | `nums: …` / `sorted: …` / `#### [...]` | 34–64 tok (paid once) |

Design points:

- **Digits, not words.** Broadcasting `"55"` instead of `"fifty-five"` is both cheaper and
  removes a word→digit conversion from every *receiver*; the sender does it once.
- **Broadcast, not DMs.** One broadcast reaches `N-1` peers for the price of one message,
  so team token cost is `O(N)` rather than `O(N²)`.
- **All `N` agents submit in round 3.** The evaluator checks agents in order and a
  non-matching `####` costs nothing but tokens, so `N` submissions give the team `N`
  independent shots at `S=1` — and because of the `break`, only the tokens up to the first
  solver are charged.
- **Two scratch lines before the answer.** `nums:` gathers own + received integers into one
  contiguous digit list, `sorted:` does the sort, then the JSON line is a pure copy. This
  costs ~20 tokens once per episode (~0.25% of reward at N=4) and makes the sort — the one
  genuinely hard step for a 0.6B — far more reliable.

Verified by `--stage selftest` against the real environment:

| N | team tokens | submit turn | R |
|---|---|---|---|
| 3 | 90 | 34 | 0.9854 |
| 4 | 119 | 44 | 0.9855 |
| 5 | 148 | 54 | 0.9855 |
| 6 | 177 | 64 | 0.9856 |

The N=6 submit turn is 64 tokens, comfortably inside the evaluator's 96-token cap — the
protocol does not break down at the held-out scale.

## 4. Training

**Stage 1 — behaviour cloning (warm start).** The scripted expert is rolled through the
*real* `SwarmCommEpisode`, so every prompt — including each `OBS:` tool result and
`[unread=k]` notification — is byte-identical to what the policy will see at eval. One
training sequence per (agent, turn), because Qwen3's chat template re-renders past
assistant turns without their `<think>` block; packing a whole conversation into one
sequence would train on prompts that never occur at generation time. ~25% of problems also
get a *recovery* example: a plausible adjacent-swap mistake followed by `OBS: IDLE`, with
loss on the corrected retry only (the mistake is context, never a target).

**Stage 2 — Team-Relative GRPO.** Per step, `B` problems × `G` independent team attempts,
sampled on-policy at temperature 1.0 (`top_p=1.0, top_k=0`, so the behaviour policy *is*
the policy and the ratio is unbiased). Team reward from the imported evaluator formula;
advantage normalized within each problem's group of `G` attempts and broadcast to every
token of every agent of that attempt — cooperative credit assignment with no critic.
Zero-variance groups are dropped. Clipped surrogate (ε=0.2), token-mean aggregation,
optional k3 KL against the LoRA-disabled reference.

**Masking.** The loss touches only tokens the policy sampled. System prompts, the private
integer, `OBS:` tool results and incoming teammate messages are context and are excluded,
which is what makes the gradient a policy gradient rather than a log-likelihood on the
environment's own text.

**Split hygiene.** Train on `N ∈ {3,4,5}` with seeds ≥ 100k; model selection on an `N=4`
dev split (seed 5000). The evaluator's seeds (N=4: 1000–1023, N=6: 2000–2007) are never
trained on, and **N=6 is never trained or selected on at all**, so the scaling number is a
real extrapolation rather than a tuned result.

**Practical constraint.** The remote dispatcher caps a run at 900 s, so training is
checkpoint- and optimizer-resumable: each dispatch loads `ckpt/current`, trains until a
wall-clock budget, saves, and records `grpo_step` in `ckpt/state.json`.

## 5. Results

See `RESULTS.md` (generated by `report.py`), `metrics_base.json` and `metrics.json`.
