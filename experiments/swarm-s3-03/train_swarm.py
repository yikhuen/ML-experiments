"""s^3 Team-Relative GRPO for a decentralized cooperative swarm on Qwen/Qwen3-0.6B.

Implements the training method of

    Jha et al., "s^3: Simple Scaling of Swarms via Cooperative Multi-agent RL"
    (arXiv:2611.08615), and the recipe in HuggingFace's `training-swarms` writeup,

adapted to the scaled-down episode budget of the read-only evaluator in
`eval_swarm.py` (4 rounds x 96 new tokens per turn, per-agent allowance L=512).

Method (faithful to the paper, Sec. 3.2-3.3):

  * Team reward (Eq. 1):   R = S * (1 - lambda * min(1, sum_i |tau_i| / (N*L))),
    lambda = 0.25, S = 1 iff *any* agent submits the exact sorted list.  The token
    cost is charged only on success, so no team is ever rewarded for quitting early.

  * Team-relative advantage (Eq. 2): for each problem we sample G *independent*
    team attempts (own names, own number assignment, own histories, own message
    board).  A_g = (R_g - mean_g R) / (std_g R + eps).  Every generated token of
    every member of team g receives A_g -- the cross-team comparison replaces
    per-agent credit assignment entirely.

  * Loss (Eq. 3):  L = -(1/|B|) sum_g (1/|T_g|) sum_{t in T_g} m_t * rho_t * A_g
    with rho_t = pi_theta(a_t|c_t) / mu(a_t|c_t) and the IcePop-style probability
    mask m_t = 1[0.2 <= rho_t <= 5.0] held fixed when differentiating.  The mean is
    token-level *within* a team and then uniform *across* teams, so teams with more
    agents or longer rollouts do not get more weight.

  * Masking: the loss is applied only to tokens an agent itself generated.  System
    prompts, tool results, notifications and incoming messages are context only.
    This is enforced structurally: every (context, generated-turn) pair is its own
    training row and only the generated tokens carry a label.

Because the *unmodified* base policy scores 0.0 solve rate and emits zero valid
tool calls (see metrics_base.json), every team reward -- and therefore every
team-relative advantage -- is identically zero and the RL gradient vanishes.  The
`sft` stage therefore warm-starts the policy on scripted broadcast/read/answer
demonstrations before `grpo` runs.  That stage is *gated*: it refuses to run if the
measured base solve rate is above --sft-gate-rate, matching the paper's own choice
to use RL-from-base whenever the task already gives signal.

Usage (remote H100, one stage per <=900s job):
    python experiments/swarm-s3-03/train_swarm.py --stage selftest
    python experiments/swarm-s3-03/train_swarm.py --stage sft
    python experiments/swarm-s3-03/train_swarm.py --stage grpo --updates 14
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# READ-ONLY import of the evaluator: guarantees the training environment, the
# prompts, the tool semantics and the reward are bit-identical to evaluation.
from eval_swarm import (  # noqa: E402
    LAMBDA_TOK,
    MODEL_ID,
    PER_AGENT_BUDGET,
    SwarmCommEpisode,
    make_problems,
)

# Episode geometry of the read-only evaluator.
MAX_ROUNDS = 4
MAX_NEW_TOKENS = 96

# Seed ranges. The evaluator owns 1000..1023 (N=4) and 2000..2007 (N=6); every
# training / internal-validation problem is drawn from disjoint ranges.
TRAIN_SEED_BASE = 500_000
VAL_SEED_BASE = 900_000


# --------------------------------------------------------------------------------------
# tokenizer / model plumbing
# --------------------------------------------------------------------------------------


def reload_volume(name: str = "ml-hf-cache") -> None:
    """Refresh the mounted Modal volume.

    The GPU worker commits /cache/hf after every job, but a warm container keeps the
    view it started with, so checkpoints written by previous jobs are invisible
    until the volume is reloaded.  Best-effort: a missing modal client is not fatal.
    """
    try:
        import modal

        modal.Volume.from_name(name).reload()
        print(f"[vol] reloaded {name}", flush=True)
    except Exception as e:  # pragma: no cover
        print(f"[vol] reload skipped ({type(e).__name__}: {e})", flush=True)


def commit_volume(name: str = "ml-hf-cache") -> None:
    """Make just-written checkpoints durable immediately, not only at job exit."""
    try:
        import modal

        modal.Volume.from_name(name).commit()
        print(f"[vol] committed {name}", flush=True)
    except Exception as e:  # pragma: no cover
        print(f"[vol] commit skipped ({type(e).__name__}: {e})", flush=True)


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(adapter: Path | None, *, trainable: bool, lora_r: int, lora_alpha: int):
    """Base Qwen3-0.6B + LoRA adapter (fresh, or resumed from `adapter`)."""
    try:
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:  # older transformers
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = True

    from peft import LoraConfig, PeftModel, get_peft_model

    if adapter is not None and (adapter / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
        print(f"[model] resumed LoRA adapter from {adapter}", flush=True)
    else:
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, cfg)
        print(f"[model] fresh LoRA adapter r={lora_r} alpha={lora_alpha}", flush=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] trainable params: {n_train/1e6:.2f}M", flush=True)
    return model


def build_prompt(tok, history: list[dict]) -> str:
    """Exactly the prompt construction used by the read-only evaluator."""
    return tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def eos_ids(tok) -> set[int]:
    out = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            out.add(i)
    return out


def trim_completion(ids: list[int], stops: set[int]) -> list[int]:
    """Cut a generated sequence at (and including) its first stop token."""
    for k, t in enumerate(ids):
        if t in stops:
            return ids[: k + 1]
    return list(ids)


def count_gen_tokens(ids: list[int], eos_id: int) -> int:
    """Token count exactly as the evaluator charges it: generated ids that are not eos."""
    return sum(1 for t in ids if t != eos_id)


# --------------------------------------------------------------------------------------
# rollouts
# --------------------------------------------------------------------------------------


@dataclass
class Row:
    """One (context, self-generated turn) pair -- the unit of the policy gradient.

    Only `comp_ids` carries loss; `prompt` (system prompt, tool results,
    notifications, incoming messages, own earlier turns) is context only.
    """

    prompt: str
    comp_ids: list[int]
    prompt_ids: list[int] | None = None


@dataclass
class TeamOutcome:
    solved: bool
    tokens: int
    reward: float
    messages: int
    broadcasts: int
    n_agents: int
    rows: list[Row] = field(default_factory=list)
    transcript: list[tuple[int, str, str]] = field(default_factory=list)


def team_reward(solved: bool, tokens: int, n_agents: int) -> float:
    """s^3 Eq. 1 -- identical to the evaluator's reward."""
    allowance = n_agents * PER_AGENT_BUDGET
    return (1.0 if solved else 0.0) * (1.0 - LAMBDA_TOK * min(1.0, tokens / max(allowance, 1)))


@torch.no_grad()
def batch_generate(
    model,
    tok,
    prompts: list[str],
    *,
    do_sample: bool,
    temperature: float,
    batch_size: int,
) -> list[list[int]]:
    model.eval()
    prev_side, tok.padding_side = tok.padding_side, "left"
    out: list[list[int]] = []
    try:
        for s in range(0, len(prompts), batch_size):
            chunk = prompts[s : s + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
            kw = dict(max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id)
            if do_sample:
                # paper: temperature 1.0, no top-p / top-k truncation, so that the
                # sampling distribution mu is the full policy and rho_t is exact.
                kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            else:
                kw.update(do_sample=False)
            gen = model.generate(**enc, **kw)
            plen = enc["input_ids"].shape[1]
            for r in range(len(chunk)):
                out.append(gen[r, plen:].tolist())
    finally:
        tok.padding_side = prev_side
    return out


@torch.no_grad()
def rollout_teams(
    model,
    tok,
    team_problems: list[dict],
    *,
    do_sample: bool,
    temperature: float = 1.0,
    gen_batch_size: int = 128,
) -> list[TeamOutcome]:
    """Decentralized asynchronous rollout of many independent teams at once.

    Each team is a full episode: N agents with private contexts acting in parallel
    rounds, mediated only by the message board.  Agent stepping order, observation
    text, token accounting and early termination mirror `eval_swarm.evaluate_checkpoint`.
    """
    stops = eos_ids(tok)
    eps = [SwarmCommEpisode(p) for p in team_problems]
    hists = [
        [
            [
                {"role": "system", "content": ep.system_prompt(i)},
                {"role": "user", "content": ep.user_prompt(i)},
            ]
            for i in range(ep.n)
        ]
        for ep in eps
    ]
    rows: list[list[Row]] = [[] for _ in eps]
    transcripts: list[list[tuple[int, str, str]]] = [[] for _ in eps]
    tokens = [0 for _ in eps]

    for _rnd in range(MAX_ROUNDS):
        slots = [(e, i) for e, ep in enumerate(eps) if not ep.solved for i in range(ep.n)]
        if not slots:
            break
        prompts = [build_prompt(tok, hists[e][i]) for (e, i) in slots]
        gens = batch_generate(
            model, tok, prompts, do_sample=do_sample, temperature=temperature, batch_size=gen_batch_size
        )
        pmap = {slot: (prompts[k], gens[k]) for k, slot in enumerate(slots)}

        for e, ep in enumerate(eps):
            if ep.solved:
                continue
            for i in range(ep.n):
                prompt_str, raw = pmap[(e, i)]
                ids = trim_completion(raw, stops)
                tokens[e] += count_gen_tokens(ids, tok.eos_token_id)
                text = tok.decode(ids, skip_special_tokens=True).strip()
                rows[e].append(Row(prompt=prompt_str, comp_ids=ids))
                transcripts[e].append((i, ep.names[i], text))
                obs, done = ep.step(i, text)
                hists[e][i].append({"role": "assistant", "content": text})
                unread = len(ep.inboxes[ep.names[i]])
                notif = f" [unread={unread}]" if unread > 0 else ""
                hists[e][i].append({"role": "user", "content": f"OBS: {obs}{notif}"})
                if done:
                    break  # team already succeeded; remaining agents do not act

    return [
        TeamOutcome(
            solved=ep.solved,
            tokens=tokens[e],
            reward=team_reward(ep.solved, tokens[e], ep.n),
            messages=ep.messages_sent,
            broadcasts=ep.broadcasts_sent,
            n_agents=ep.n,
            rows=rows[e],
            transcript=transcripts[e],
        )
        for e, ep in enumerate(eps)
    ]


# --------------------------------------------------------------------------------------
# problems
# --------------------------------------------------------------------------------------


def problem_pool(size: int, n_agents: int, seed_base: int) -> list[dict]:
    return make_problems(size, n_agents, seed_offset=seed_base)


def team_variant(prob: dict, tag: int) -> dict:
    """An independent team attempt at the same problem (same multiset of integers).

    Per the paper, the G attempts in a group differ in agent names, in which agent
    holds which integer, and in peer ordering -- only the problem is shared.
    """
    rng = random.Random(tag)
    nums = list(prob["nums"])
    rng.shuffle(nums)
    names = [f"agent_{k}" for k in rng.sample(range(1, 65), len(nums))]
    return {"seed": tag, "nums": nums, "names": names, "target": sorted(nums)}


# --------------------------------------------------------------------------------------
# scripted demonstrations (warm start)
# --------------------------------------------------------------------------------------

PROTOCOL_HINT = "broadcast-once / read-once / answer"


def scripted_rows(tok, prob: dict, *, scratch: bool) -> list[Row]:
    """Rows for the minimal cooperative protocol, simulated through the real env.

    round 1: every agent broadcasts its integer in digits (one broadcast, no DMs)
    round 2: every agent reads its inbox once (N-1 messages arrive together)
    round 3: every agent can emit the sorted list

    Round-3 rows are recorded for *all* agents even though the environment stops
    at the first correct submission: at evaluation time agent k only gets to answer
    if agents 0..k-1 answered wrongly, so every agent must know how to answer for
    the team's fallback chain to work.
    """
    stops_id = tok.eos_token_id
    ep = SwarmCommEpisode(prob)
    hists = [
        [
            {"role": "system", "content": ep.system_prompt(i)},
            {"role": "user", "content": ep.user_prompt(i)},
        ]
        for i in range(ep.n)
    ]
    rows: list[Row] = []

    def emit(i: int, text: str, advance: bool) -> None:
        rows.append(
            Row(
                prompt=build_prompt(tok, hists[i]),
                comp_ids=tok(text, add_special_tokens=False)["input_ids"] + [stops_id],
            )
        )
        if not advance:
            return
        obs, _done = ep.step(i, text)
        hists[i].append({"role": "assistant", "content": text})
        unread = len(ep.inboxes[ep.names[i]])
        notif = f" [unread={unread}]" if unread > 0 else ""
        hists[i].append({"role": "user", "content": f"OBS: {obs}{notif}"})

    for i in range(ep.n):
        emit(i, f'TOOL: message(to="all", text="{ep.nums[i]}")', advance=True)
    for i in range(ep.n):
        emit(i, "TOOL: read_messages()", advance=True)

    answer = json.dumps(sorted(ep.nums))
    for i in range(ep.n):  # noqa: PLR1702
        if scratch:
            # own integer first, then teammates in inbox order: a copy step before
            # the sort, which is what a 0.6B policy without thinking needs.
            seen = [ep.nums[i]] + [ep.nums[j] for j in range(ep.n) if j != i]
            text = "nums: " + ",".join(str(x) for x in seen) + f" #### {answer}"
        else:
            text = f"#### {answer}"
        emit(i, text, advance=False)

    return rows


# Action mix of the primer policy. Deliberately high-entropy and strategy-free:
# it fixes the *interface* (which the base policy cannot produce at all -- it emits
# zero valid tool calls) without encoding any cooperative strategy.
PRIMER_ACTIONS = (("message", 0.35), ("read", 0.30), ("notify", 0.05), ("answer", 0.30))
_MSG_RE_BODY = re.compile(r"\s*[^:]+:\s*(\d+)\s*$")


def _weighted(rng: random.Random, options) -> str:
    u = rng.random() * sum(w for _, w in options)
    acc = 0.0
    for name, w in options:
        acc += w
        if u <= acc:
            return name
    return options[-1][0]


def primer_rows(
    tok,
    prob: dict,
    rng: random.Random,
    *,
    p_broadcast: float = 0.7,
    p_sorted: float = 0.3,
) -> list[Row]:
    """Strategy-agnostic syntax/format primer, simulated through the real env.

    Each agent picks a *random* action each round and, when it answers, emits a
    *random permutation* of the integers it happens to know so far (sorted only with
    probability `p_sorted`).  So the primer teaches only:
      - the surface syntax of message()/read_messages()/check_notifications(),
      - that a message body can carry one's own integer (the system prompt already
        shows an example broadcast, as in the paper's setup),
      - the `#### [...]` answer format.

    It deliberately teaches *nothing* about the cooperative strategy that the reward
    actually selects for: broadcast vs. DM, when to read, answering only once the
    team's information is complete, ordering the list, or being terse.  Those are
    what Team-Relative GRPO has to discover, and the resulting policy sits in the
    few-percent success regime where team rewards still have variance.
    """
    ep = SwarmCommEpisode(prob)
    hists = [
        [
            {"role": "system", "content": ep.system_prompt(i)},
            {"role": "user", "content": ep.user_prompt(i)},
        ]
        for i in range(ep.n)
    ]
    known: list[list[int]] = [[ep.nums[i]] for i in range(ep.n)]
    rows: list[Row] = []

    for _rnd in range(MAX_ROUNDS):
        if ep.solved:
            break
        for i in range(ep.n):
            kind = _weighted(rng, PRIMER_ACTIONS)
            if kind == "message":
                if rng.random() < p_broadcast:
                    to = "all"
                else:
                    to = rng.choice([nm for nm in ep.names if nm != ep.names[i]])
                text = f'TOOL: message(to="{to}", text="{ep.nums[i]}")'
            elif kind == "read":
                text = "TOOL: read_messages()"
            elif kind == "notify":
                text = "TOOL: check_notifications()"
            else:
                vals = list(known[i])
                rng.shuffle(vals)
                if rng.random() < p_sorted:
                    vals.sort()
                text = f"#### {json.dumps(vals)}"

            rows.append(
                Row(
                    prompt=build_prompt(tok, hists[i]),
                    comp_ids=tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id],
                )
            )
            obs, done = ep.step(i, text)
            if kind == "read" and obs.startswith("MESSAGES:"):
                for part in obs.split("MESSAGES:", 1)[1].split(" | "):
                    m = _MSG_RE_BODY.match(part)
                    if m:
                        known[i].append(int(m.group(1)))
            hists[i].append({"role": "assistant", "content": text})
            unread = len(ep.inboxes[ep.names[i]])
            notif = f" [unread={unread}]" if unread > 0 else ""
            hists[i].append({"role": "user", "content": f"OBS: {obs}{notif}"})
            if done:
                break

    return rows


# --------------------------------------------------------------------------------------
# log-prob machinery (shared by SFT and GRPO)
# --------------------------------------------------------------------------------------


def prepare_rows(tok, rows: list[Row]) -> None:
    for r in rows:
        if r.prompt_ids is None:
            r.prompt_ids = tok(r.prompt)["input_ids"]


def row_len(r: Row) -> int:
    return len(r.prompt_ids or []) + len(r.comp_ids)


def forward_token_logprobs(model, tok, batch: list[Row]):
    """Per-token log pi(a_t | c_t) for the generated tokens of each row.

    Returns (logprobs, mask) of shape [B, L-1]; mask is 1 exactly on self-generated
    tokens, which is how system / tool / incoming-message tokens are kept out of
    the gradient.
    """
    device = model.device
    seqs = [(r.prompt_ids or []) + r.comp_ids for r in batch]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    input_ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    gen_mask = torch.zeros((len(seqs), L), dtype=torch.float)
    for b, (s, r) in enumerate(zip(seqs, batch)):
        input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[b, : len(s)] = 1
        gen_mask[b, len(s) - len(r.comp_ids) : len(s)] = 1.0

    input_ids, attn, gen_mask = input_ids.to(device), attn.to(device), gen_mask.to(device)
    logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    logp = -F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        reduction="none",
    ).view(targets.shape)
    return logp, gen_mask[:, 1:]


def microbatches(rows: list[Row], max_rows: int, max_tokens: int) -> list[list[Row]]:
    """Length-sorted microbatches with both a row cap and a padded-token cap."""
    order = sorted(range(len(rows)), key=lambda k: row_len(rows[k]))
    out, cur, cur_max = [], [], 0
    for k in order:
        r = rows[k]
        nmax = max(cur_max, row_len(r))
        if cur and (len(cur) + 1 > max_rows or nmax * (len(cur) + 1) > max_tokens):
            out.append(cur)
            cur, cur_max = [r], row_len(r)
        else:
            cur.append(r)
            cur_max = nmax
    if cur:
        out.append(cur)
    return out


# --------------------------------------------------------------------------------------
# internal greedy validation (the read-only evaluator stays the source of truth)
# --------------------------------------------------------------------------------------


def quick_eval(model, tok, problems: list[dict], *, gen_batch_size: int = 96) -> dict:
    outs = rollout_teams(model, tok, problems, do_sample=False, gen_batch_size=gen_batch_size)
    m = max(len(outs), 1)
    sr = sum(o.solved for o in outs) / m
    mean_tok = sum(o.tokens for o in outs) / m
    n = outs[0].n_agents if outs else 0
    return {
        "n_problems": len(outs),
        "n_agents": n,
        "solve_rate": round(sr, 4),
        "mean_team_reward": round(sum(o.reward for o in outs) / m, 4),
        "mean_team_tokens": round(mean_tok, 1),
        "token_efficiency": round(sr * n * PER_AGENT_BUDGET / max(mean_tok, 1.0), 4),
        "mean_messages": round(sum(o.messages for o in outs) / m, 2),
        "mean_broadcasts": round(sum(o.broadcasts for o in outs) / m, 2),
    }


# --------------------------------------------------------------------------------------
# stage: SFT warm start
# --------------------------------------------------------------------------------------


def base_solve_rate(args) -> float | None:
    p = Path(args.sft_gate_metrics)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
        return float(d["eval_n4"]["solve_rate"])
    except Exception:
        return None


def run_sft(args, tok, log: dict) -> None:
    rate = base_solve_rate(args)
    log["base_solve_rate_gate"] = rate
    if rate is None:
        print(f"[sft] WARNING: no base metrics at {args.sft_gate_metrics}; proceeding.", flush=True)
    elif rate > args.sft_gate_rate:
        raise SystemExit(
            f"[sft] refusing to warm-start: measured base solve rate {rate:.3f} > "
            f"{args.sft_gate_rate:.3f}. RL has signal; run --stage grpo from the base policy."
        )
    else:
        print(f"[sft] gate ok: base solve rate {rate:.3f} <= {args.sft_gate_rate:.3f}", flush=True)

    pool = problem_pool(args.sft_problems, args.sft_agents, TRAIN_SEED_BASE)
    rows: list[Row] = []
    rng_demo = random.Random(args.seed + 991)
    for pi, prob in enumerate(pool):
        variant = team_variant(prob, TRAIN_SEED_BASE + pi)
        if args.sft_mode == "primer":
            rows.extend(primer_rows(tok, variant, rng_demo, p_sorted=args.primer_p_sorted))
        else:
            rows.extend(scripted_rows(tok, variant, scratch=not args.no_scratch))
    prepare_rows(tok, rows)
    if args.sft_mode == "primer":
        print(f"[sft] mode=primer: {len(rows)} syntax/format rows (no strategy taught)", flush=True)
    else:
        print(
            f"[sft] mode=protocol: {len(rows)} rows ({PROTOCOL_HINT}, scratch={not args.no_scratch})",
            flush=True,
        )
    for r in rows[:4] + rows[-2:]:
        print("[sft]   demo:", repr(tok.decode(r.comp_ids)), flush=True)

    model = load_model(
        Path(args.init_adapter) if args.init_adapter else None,
        trainable=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.sft_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    rng = random.Random(args.seed)
    steps_total = args.sft_epochs * math.ceil(len(rows) / args.sft_batch)
    step = 0
    t0 = time.time()
    hist = []
    for epoch in range(args.sft_epochs):
        rng.shuffle(rows)
        for s in range(0, len(rows), args.sft_batch):
            batch = rows[s : s + args.sft_batch]
            model.train()
            opt.zero_grad(set_to_none=True)
            tot_loss, tot_tok = 0.0, 0
            for mb in microbatches(batch, args.micro_rows, args.micro_tokens):
                logp, mask = forward_token_logprobs(model, tok, mb)
                ntok = mask.sum()
                loss = -(logp * mask).sum() / ntok.clamp(min=1)
                (loss * (ntok / max(sum(len(r.comp_ids) for r in batch), 1))).backward()
                tot_loss += float(loss.detach()) * float(ntok)
                tot_tok += int(ntok)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            # cosine decay
            frac = step / max(steps_total - 1, 1)
            for g in opt.param_groups:
                g["lr"] = args.sft_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            opt.step()
            step += 1
            if step % 25 == 0 or step == steps_total:
                nll = tot_loss / max(tot_tok, 1)
                print(
                    f"[sft] step {step}/{steps_total} epoch {epoch} nll {nll:.4f} "
                    f"grad {float(gn):.3f} lr {opt.param_groups[0]['lr']:.2e} "
                    f"{time.time()-t0:.0f}s",
                    flush=True,
                )
                hist.append({"step": step, "nll": round(nll, 5), "grad_norm": round(float(gn), 4)})

    log["sft"] = {
        "mode": args.sft_mode,
        "rows": len(rows),
        "epochs": args.sft_epochs,
        "lr": args.sft_lr,
        "scratch": not args.no_scratch,
        "agents": args.sft_agents,
        "steps": step,
        "seconds": round(time.time() - t0, 1),
        "history": hist,
    }

    out = Path(args.save_adapter)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    commit_volume()
    print(f"[sft] saved adapter -> {out}", flush=True)

    if args.eval_after:
        for n, cnt in ((4, args.val_problems), (6, args.val_problems_n6)):
            res = quick_eval(model, tok, problem_pool(cnt, n, VAL_SEED_BASE + 1000 * n))
            print(f"[sft] internal val N={n}: {json.dumps(res)}", flush=True)
            log.setdefault("sft_val", {})[f"n{n}"] = res


# --------------------------------------------------------------------------------------
# stage: Team-Relative GRPO
# --------------------------------------------------------------------------------------


def grpo_advantages(rewards: list[float], group_size: int, eps: float = 1e-8) -> tuple[list[float], float]:
    """s^3 Eq. 2: group-normalize the G independent team attempts of each problem."""
    adv = [0.0] * len(rewards)
    degenerate = 0
    n_groups = len(rewards) // group_size
    for g in range(n_groups):
        chunk = rewards[g * group_size : (g + 1) * group_size]
        mu = sum(chunk) / len(chunk)
        var = sum((r - mu) ** 2 for r in chunk) / len(chunk)
        sd = math.sqrt(var)
        if sd < 1e-6:
            degenerate += 1
        for k, r in enumerate(chunk):
            adv[g * group_size + k] = (r - mu) / (sd + eps)
    return adv, degenerate / max(n_groups, 1)


def run_grpo(args, tok, log: dict) -> None:
    init = Path(args.init_adapter) if args.init_adapter else Path(args.save_adapter)
    model = load_model(
        init if (init / "adapter_config.json").exists() else None,
        trainable=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.grpo_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    opt_state = Path(args.save_adapter) / "optimizer.pt"
    if args.resume_optimizer and opt_state.exists():
        try:
            opt.load_state_dict(torch.load(str(opt_state), map_location=model.device))
            print(f"[grpo] resumed optimizer state from {opt_state}", flush=True)
        except Exception as e:  # pragma: no cover
            print(f"[grpo] could not resume optimizer state: {e}", flush=True)

    agent_counts = [int(x) for x in str(args.train_agents).split(",")]
    pools = {n: problem_pool(args.pool_size, n, TRAIN_SEED_BASE + 10_000 * n) for n in agent_counts}
    rng = random.Random(args.seed + 7)

    hist = log.setdefault("grpo", {}).setdefault("history", [])
    log["grpo"].update(
        {
            "group_size": args.group_size,
            "problems_per_update": args.problems_per_update,
            "train_agents": agent_counts,
            "lr": args.grpo_lr,
            "kl_coef": args.kl_coef,
            "temperature": args.temperature,
            "rho_mask": [args.rho_lo, args.rho_hi],
            "inner_epochs": args.inner_epochs,
        }
    )

    t0 = time.time()
    done_updates = 0
    for update in range(args.updates):
        if time.time() - t0 > args.max_seconds:
            print(f"[grpo] time budget reached after {update} updates", flush=True)
            break
        tu = time.time()

        # ---- rollout: P problems x G independent team attempts -----------------
        n_agents = agent_counts[update % len(agent_counts)]
        chosen = [rng.choice(pools[n_agents]) for _ in range(args.problems_per_update)]
        team_problems: list[dict] = []
        for pi, prob in enumerate(chosen):
            for g in range(args.group_size):
                team_problems.append(team_variant(prob, rng.randrange(1, 2**31)))
        outs = rollout_teams(
            model,
            tok,
            team_problems,
            do_sample=True,
            temperature=args.temperature,
            gen_batch_size=args.gen_batch_size,
        )
        t_roll = time.time() - tu

        rewards = [o.reward for o in outs]
        adv, degen = grpo_advantages(rewards, args.group_size)

        rows: list[Row] = []
        row_adv: list[float] = []
        row_team: list[int] = []
        team_tok_count: dict[int, int] = {}
        kept_teams = 0
        for ti, (o, a) in enumerate(zip(outs, adv)):
            if abs(a) < 1e-6 or not o.rows:
                continue  # zero advantage contributes no gradient
            kept_teams += 1
            ntok = sum(len(r.comp_ids) for r in o.rows)
            if ntok == 0:
                continue
            team_tok_count[ti] = ntok
            for r in o.rows:
                rows.append(r)
                row_adv.append(a)
                row_team.append(ti)

        solved_frac = sum(o.solved for o in outs) / len(outs)
        mean_rew = sum(rewards) / len(rewards)
        mean_tok = sum(o.tokens for o in outs) / len(outs)
        mean_bcast = sum(o.broadcasts for o in outs) / len(outs)
        mean_msgs = sum(o.messages for o in outs) / len(outs)

        if not rows:
            print(
                f"[grpo] update {update}: no gradient (all groups degenerate) "
                f"S={solved_frac:.3f} R={mean_rew:.3f}",
                flush=True,
            )
            hist.append(
                {
                    "update": done_updates,
                    "n_agents": n_agents,
                    "solve_rate": round(solved_frac, 4),
                    "mean_reward": round(mean_rew, 4),
                    "mean_team_tokens": round(mean_tok, 1),
                    "degenerate_groups": round(degen, 3),
                    "skipped": True,
                }
            )
            done_updates += 1
            continue

        prepare_rows(tok, rows)
        idx_of = {id(r): k for k, r in enumerate(rows)}

        # ---- sampling-policy log-probs mu (exact; rho_t = 1 on the first pass) --
        mbs = microbatches(rows, args.micro_rows, args.micro_tokens)
        mu_logp: dict[int, torch.Tensor] = {}
        ref_logp: dict[int, torch.Tensor] = {}
        model.eval()
        with torch.no_grad():
            for mb in mbs:
                lp, mask = forward_token_logprobs(model, tok, mb)
                mu_logp[id(mb[0])] = (lp * mask).detach()
            if args.kl_coef > 0.0:
                with model.disable_adapter():
                    for mb in mbs:
                        lp, mask = forward_token_logprobs(model, tok, mb)
                        ref_logp[id(mb[0])] = (lp * mask).detach()

        n_teams_norm = max(kept_teams, 1)
        stats = {"loss": 0.0, "kl": 0.0, "masked": 0.0, "ntok": 0}
        for inner in range(args.inner_epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            for mb in mbs:
                logp, mask = forward_token_logprobs(model, tok, mb)
                mu = mu_logp[id(mb[0])]
                ratio = torch.exp((logp - mu).clamp(-20, 20)) * mask
                m_t = ((ratio >= args.rho_lo) & (ratio <= args.rho_hi)).float().detach() * mask

                # per-token weight A_g / (|B| * |T_g|): token-level mean inside a
                # team, then uniform mean across teams.
                w = torch.zeros_like(mask)
                for b, r in enumerate(mb):
                    k = idx_of[id(r)]
                    w[b] = row_adv[k] / (n_teams_norm * team_tok_count[row_team[k]])
                loss = -(w * m_t * ratio).sum()

                if args.kl_coef > 0.0:
                    ref = ref_logp[id(mb[0])]
                    d = (ref - logp).clamp(-20, 20)
                    k3 = (torch.exp(d) - d - 1.0) * mask
                    wk = torch.zeros_like(mask)
                    for b, r in enumerate(mb):
                        k = idx_of[id(r)]
                        wk[b] = args.kl_coef / (n_teams_norm * team_tok_count[row_team[k]])
                    kl = (wk * k3).sum()
                    loss = loss + kl
                    stats["kl"] += float(kl)

                loss.backward()
                stats["loss"] += float(loss)
                stats["masked"] += float((mask - m_t).sum())
                stats["ntok"] += int(mask.sum())
            gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()

        rec = {
            "update": done_updates,
            "n_agents": n_agents,
            "solve_rate": round(solved_frac, 4),
            "mean_reward": round(mean_rew, 4),
            "mean_team_tokens": round(mean_tok, 1),
            "mean_broadcasts": round(mean_bcast, 2),
            "mean_messages": round(mean_msgs, 2),
            "degenerate_groups": round(degen, 3),
            "teams_with_grad": kept_teams,
            "rows": len(rows),
            "loss": round(stats["loss"], 5),
            "kl": round(stats["kl"], 6),
            "rho_masked_frac": round(stats["masked"] / max(stats["ntok"], 1), 4),
            "grad_norm": round(float(gn), 4),
            "roll_s": round(t_roll, 1),
            "update_s": round(time.time() - tu, 1),
        }
        hist.append(rec)
        print(
            f"[grpo] u{done_updates:03d} N={n_agents} S={solved_frac:.3f} R={mean_rew:.3f} "
            f"tok={mean_tok:.0f} bcast={mean_bcast:.2f} teams={kept_teams}/{len(outs)} "
            f"degen={degen:.2f} rows={len(rows)} gn={float(gn):.3f} "
            f"roll={t_roll:.0f}s tot={time.time()-tu:.0f}s",
            flush=True,
        )
        done_updates += 1

        if args.save_every and done_updates % args.save_every == 0:
            out = Path(args.save_adapter)
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out))
            torch.save(opt.state_dict(), str(out / "optimizer.pt"))
            commit_volume()
            print(f"[grpo] checkpointed -> {out}", flush=True)

    out = Path(args.save_adapter)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    torch.save(opt.state_dict(), str(out / "optimizer.pt"))
    commit_volume()
    print(f"[grpo] saved adapter -> {out} after {done_updates} updates", flush=True)
    log["grpo"]["updates_done"] = done_updates
    log["grpo"]["seconds"] = round(time.time() - t0, 1)

    if args.eval_after:
        for n, cnt in ((4, args.val_problems), (6, args.val_problems_n6)):
            res = quick_eval(model, tok, problem_pool(cnt, n, VAL_SEED_BASE + 1000 * n))
            print(f"[grpo] internal val N={n}: {json.dumps(res)}", flush=True)
            log.setdefault("grpo_val", {})[f"n{n}"] = res


# --------------------------------------------------------------------------------------
# stage: probe -- is there any team-relative signal to learn from?
# --------------------------------------------------------------------------------------


def run_probe(args, tok, log: dict) -> None:
    """One GRPO-shaped rollout batch, reporting whether advantages are non-degenerate.

    This is the quantity that decides whether RL can run at all: a group of G team
    attempts contributes gradient only if its G rewards are not all equal.
    """
    init = Path(args.init_adapter) if args.init_adapter else Path(args.save_adapter)
    use = init if (init / "adapter_config.json").exists() else None
    if use is None:
        print("[probe] no adapter found -> probing the BASE policy", flush=True)
    model = load_model(use, trainable=False, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    rng = random.Random(args.seed + 31)

    for n in [int(x) for x in str(args.train_agents).split(",")]:
        pool = problem_pool(args.pool_size, n, TRAIN_SEED_BASE + 10_000 * n)
        chosen = [rng.choice(pool) for _ in range(args.problems_per_update)]
        team_problems = [
            team_variant(p, rng.randrange(1, 2**31)) for p in chosen for _ in range(args.group_size)
        ]
        t0 = time.time()
        outs = rollout_teams(
            model,
            tok,
            team_problems,
            do_sample=True,
            temperature=args.temperature,
            gen_batch_size=args.gen_batch_size,
        )
        secs = time.time() - t0
        rewards = [o.reward for o in outs]
        _adv, degen = grpo_advantages(rewards, args.group_size)
        rec = {
            "n_agents": n,
            "teams": len(outs),
            "sampled_solve_rate": round(sum(o.solved for o in outs) / len(outs), 4),
            "mean_reward": round(sum(rewards) / len(rewards), 4),
            "max_reward": round(max(rewards), 4),
            "mean_team_tokens": round(sum(o.tokens for o in outs) / len(outs), 1),
            "mean_broadcasts": round(sum(o.broadcasts for o in outs) / len(outs), 2),
            "mean_messages": round(sum(o.messages for o in outs) / len(outs), 2),
            "degenerate_groups": round(degen, 3),
            "usable_groups": round(1.0 - degen, 3),
            "rollout_seconds": round(secs, 1),
            "rows": sum(len(o.rows) for o in outs),
        }
        print(f"[probe] {json.dumps(rec)}", flush=True)
        log.setdefault("probe", {})[f"n{n}"] = rec

        for tag, want in (("solved", True), ("failed", False)):
            ex = next((o for o in outs if o.solved is want), None)
            if ex is None:
                continue
            print(f"[probe] --- example {tag} team (N={n}, R={ex.reward:.3f}) ---", flush=True)
            for ai, nm, txt in ex.transcript[: 3 * n]:
                print(f"[probe]   {nm}: {txt!r}", flush=True)


# --------------------------------------------------------------------------------------
# stage: selftest (no training) -- parity checks against the read-only evaluator
# --------------------------------------------------------------------------------------


def run_selftest(args, tok, log: dict) -> None:
    ok = True

    # 1. reward parity with the evaluator's formula
    r = team_reward(True, 140, 4)
    expect = 1.0 * (1.0 - 0.25 * min(1.0, 140 / 2048))
    print(f"[selftest] reward(S=1,tok=140,N=4) = {r:.6f} (expect {expect:.6f})")
    ok &= abs(r - expect) < 1e-12
    ok &= team_reward(False, 140, 4) == 0.0

    # 2. tokenizer round-trip: the evaluator tokenizes templated prompts with
    #    default add_special_tokens, so training rows must do the same.
    prob = make_problems(1, 4, seed_offset=TRAIN_SEED_BASE)[0]
    ep = SwarmCommEpisode(prob)
    h = [
        {"role": "system", "content": ep.system_prompt(0)},
        {"role": "user", "content": ep.user_prompt(0)},
    ]
    s = build_prompt(tok, h)
    a, b = tok(s)["input_ids"], tok(s, add_special_tokens=False)["input_ids"]
    print(f"[selftest] prompt tokens: default={len(a)} no_special={len(b)} identical={a == b}")
    print(f"[selftest] eos_token={tok.eos_token!r} id={tok.eos_token_id} stops={sorted(eos_ids(tok))}")
    print(f"[selftest] templated prompt tail: {s[-120:]!r}")

    # 3. the scripted protocol must actually solve the episode through the real env
    stops_id = tok.eos_token_id
    solved_n, tok_n = {}, {}
    for n in (4, 6):
        p = make_problems(1, n, seed_offset=TRAIN_SEED_BASE + 55)[0]
        e = SwarmCommEpisode(p)
        total = 0
        acted = [[] for _ in range(e.n)]
        for rnd in range(MAX_ROUNDS):
            if e.solved:
                break
            for i in range(e.n):
                if rnd == 0:
                    t = f'TOOL: message(to="all", text="{e.nums[i]}")'
                elif rnd == 1:
                    t = "TOOL: read_messages()"
                else:
                    seen = [e.nums[i]] + [e.nums[j] for j in range(e.n) if j != i]
                    t = "nums: " + ",".join(map(str, seen)) + f" #### {json.dumps(sorted(e.nums))}"
                total += len(tok(t, add_special_tokens=False)["input_ids"])
                acted[i].append(t)
                _obs, done = e.step(i, t)
                if done:
                    break
        solved_n[n], tok_n[n] = e.solved, total
        rew = team_reward(e.solved, total, e.n)
        print(
            f"[selftest] scripted protocol N={n}: solved={e.solved} team_tokens={total} "
            f"reward={rew:.4f} bcasts={e.broadcasts_sent} msgs={e.messages_sent}"
        )
        ok &= e.solved
        ok &= total < e.n * PER_AGENT_BUDGET

    # 4. demo rows are well formed and inside the per-turn generation budget
    rows = scripted_rows(tok, prob, scratch=not args.no_scratch)
    longest = max(len(r.comp_ids) for r in rows)
    print(f"[selftest] demo rows per N=4 episode: {len(rows)} longest completion: {longest} tokens")
    ok &= longest <= MAX_NEW_TOKENS
    ok &= len(rows) == 3 * 4
    for r in rows[:1] + rows[-1:]:
        print(f"[selftest]   completion: {tok.decode(r.comp_ids)!r}")

    # 5. group normalization
    a1, d1 = grpo_advantages([1.0, 0.0, 1.0, 0.0], 4)
    print(f"[selftest] advantages([1,0,1,0]) = {[round(x,4) for x in a1]} degenerate={d1}")
    ok &= abs(sum(a1)) < 1e-6 and abs(a1[0] - 1.0) < 1e-6
    _a2, d2 = grpo_advantages([0.0, 0.0, 0.0, 0.0], 4)
    ok &= d2 == 1.0
    print(f"[selftest] all-zero group flagged degenerate: {d2 == 1.0}")

    # 6. seed disjointness from the evaluator's held-out problems
    eval_seeds = set(range(1000, 1024)) | set(range(2000, 2008))
    train_seeds = {p["seed"] for n in (4, 6) for p in problem_pool(args.pool_size, n, TRAIN_SEED_BASE + 10_000 * n)}
    val_seeds = {p["seed"] for n in (4, 6) for p in problem_pool(64, n, VAL_SEED_BASE + 1000 * n)}
    overlap = (train_seeds | val_seeds) & eval_seeds
    print(f"[selftest] train/val seed overlap with held-out eval seeds: {len(overlap)}")
    ok &= not overlap

    log["selftest_passed"] = bool(ok)
    print(f"[selftest] {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


# --------------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["selftest", "sft", "probe", "grpo"], default="grpo")
    p.add_argument("--state-dir", default=os.environ.get("SWARM_STATE_DIR", "/cache/hf/swarm_s3_03"))
    p.add_argument("--save-adapter", default=None, help="default: <state-dir>/adapter")
    p.add_argument("--init-adapter", default=None, help="adapter to initialize from (default: --save-adapter)")
    p.add_argument("--log-out", default=None, help="default: experiments/swarm-s3-03/train_log_<stage>.json")

    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)

    # SFT warm start
    p.add_argument(
        "--sft-mode",
        choices=["primer", "protocol"],
        default="primer",
        help="primer: tool/answer syntax only, no strategy (warm start for GRPO). "
        "protocol: full scripted broadcast/read/answer demos (oracle-protocol control).",
    )
    p.add_argument("--primer-p-sorted", type=float, default=0.3)
    p.add_argument("--sft-problems", type=int, default=192)
    p.add_argument("--sft-agents", type=int, default=4)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--sft-batch", type=int, default=32)
    p.add_argument("--no-scratch", action="store_true", help="demos answer with no scratch step")
    p.add_argument("--sft-gate-metrics", default=str(HERE / "metrics_base.json"))
    p.add_argument("--sft-gate-rate", type=float, default=0.05)

    # GRPO
    p.add_argument("--updates", type=int, default=14)
    p.add_argument("--group-size", type=int, default=8, help="G independent team attempts per problem")
    p.add_argument("--problems-per-update", type=int, default=4)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--train-agents", default="4", help="team sizes to train on, e.g. 4 or 3,4,5")
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--rho-lo", type=float, default=0.2)
    p.add_argument("--rho-hi", type=float, default=5.0)
    p.add_argument("--inner-epochs", type=int, default=1)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=4)
    p.add_argument("--resume-optimizer", action="store_true", default=True)
    p.add_argument("--no-resume-optimizer", dest="resume_optimizer", action="store_false")

    # shared compute knobs
    p.add_argument("--gen-batch-size", type=int, default=128)
    p.add_argument("--micro-rows", type=int, default=8)
    p.add_argument("--micro-tokens", type=int, default=4096)
    p.add_argument("--max-seconds", type=float, default=620.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-after", action="store_true", default=True)
    p.add_argument("--no-eval-after", dest="eval_after", action="store_false")
    p.add_argument("--val-problems", type=int, default=24)
    p.add_argument("--val-problems-n6", type=int, default=8)

    args = p.parse_args()
    if args.save_adapter is None:
        args.save_adapter = str(Path(args.state_dir) / "adapter")
    if args.log_out is None:
        args.log_out = str(HERE / f"train_log_{args.stage}.json")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = load_tokenizer()
    log: dict = {
        "stage": args.stage,
        "model_id": MODEL_ID,
        "args": {k: v for k, v in vars(args).items()},
        "env": {
            "max_rounds": MAX_ROUNDS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "per_agent_budget": PER_AGENT_BUDGET,
            "lambda_tok": LAMBDA_TOK,
        },
    }
    t0 = time.time()
    if args.stage != "selftest":
        reload_volume()
    try:
        if args.stage == "selftest":
            run_selftest(args, tok, log)
        elif args.stage == "sft":
            run_sft(args, tok, log)
        elif args.stage == "probe":
            run_probe(args, tok, log)
        else:
            run_grpo(args, tok, log)
    finally:
        log["wall_seconds"] = round(time.time() - t0, 1)
        Path(args.log_out).write_text(json.dumps(log, indent=2, default=str))
        print(f"[log] wrote {args.log_out}", flush=True)


if __name__ == "__main__":
    main()
