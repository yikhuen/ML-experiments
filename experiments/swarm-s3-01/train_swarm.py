"""s^3 Team-Relative GRPO for a decentralized cooperative swarm sharing one Qwen/Qwen3-0.6B policy.

Replicates/extends Jha et al., "s^3" (arXiv:2611.08615) Team-Relative GRPO in the style of
Hugging Face's `training-swarms` recipe:

  * Decentralized rollouts. N agents act asynchronously through the same tool surface the
    evaluator exposes -- message(to, text) / read_messages() / check_notifications() -- each
    holding private information. All N agents share ONE policy (parameter sharing), so the
    gradient is an expectation over roles.
  * Team reward with token efficiency:      R = S * (1 - 0.25 * min(1, team_tokens / (N * L)))
    with S = 1 iff ANY agent emits the exact sorted list, L = 512 per-agent budget.
  * Team-relative advantage. For each problem we draw G *independent team attempts* and
    normalize the team reward within that group:  A = (R - mean_G R) / (std_G R + eps).
    Every token emitted by every agent of a team attempt receives that team's advantage --
    cooperative credit assignment, no per-agent critic.
  * Strict action masking. The policy gradient only touches tokens the policy itself
    sampled. System prompts, user turns, tool results (`OBS:`) and incoming teammate
    messages are context-only and are masked out of the loss.
  * Clipped surrogate objective with optional KL-to-reference, PPO-style ratio against the
    behaviour policy, token-mean aggregation.

Because the base policy scores exactly 0.0 reward / 0 parsed messages (see metrics_base.json),
every team attempt is a tie at R=0 and all group-relative advantages vanish. We therefore
warm-start with behaviour cloning on a scripted expert protocol (the regime the paper
prescribes when the base solve rate is ~0), then run real Team-Relative GRPO on top.

The environment and the reward are *imported* from the read-only evaluator so that training
and evaluation share one implementation and cannot drift.

Usage (remote H100, 900 s per dispatch, so training is checkpoint-resumable):

    python train_swarm.py --stage selftest
    python train_swarm.py --stage sft   --max-seconds 700
    python train_swarm.py --stage grpo  --max-seconds 700   # repeat to accumulate steps
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_swarm import (  # noqa: E402  (read-only import: shared env + exact reward)
    LAMBDA_TOK,
    MODEL_ID,
    PER_AGENT_BUDGET,
    SwarmCommEpisode,
    evaluate_checkpoint,
    make_problems,
)

# --------------------------------------------------------------------------------------
# Split hygiene.  The evaluator owns seeds 1000-1023 (N=4) and 2000-2007 (N=6).
# Dev (model selection) uses N=4 only, so the N=6 scaling result stays untouched/held-out.
# --------------------------------------------------------------------------------------
TRAIN_SEED_BASE = 100_000
DEV_SEED_BASE = 5_000
TRAIN_AGENT_COUNTS = (3, 4, 5)  # N=6 is never trained on -> genuine scale extrapolation
RESERVED_SEEDS = set(range(1000, 1024)) | set(range(2000, 2008)) | set(range(5000, 5064))

EOS_ID = 151645  # <|im_end|>  (tokenizer.eos_token_id for Qwen3)


# ======================================================================================
# Scripted expert ("clean protocol") used only for the behaviour-cloning warm start
# ======================================================================================

def broadcast_text(value: int) -> str:
    """Round 1: publish your private integer to the whole team, in digits, nothing else."""
    return f'TOOL: message(to="all", text="{value}")'


READ_TEXT = "TOOL: read_messages()"


def parse_obs_numbers(obs: str) -> list[int]:
    """Extract teammate integers from a `MESSAGES: name: 86 | name: 98` tool result."""
    if not obs.startswith("MESSAGES:"):
        return []
    out: list[int] = []
    for part in obs[len("MESSAGES:"):].split("|"):
        m = re.search(r":\s*(\d+)\s*$", part.strip())
        if m:
            out.append(int(m.group(1)))
    return out


def submit_text(own: int, received: list[int], corrupt: bool = False, rng: random.Random | None = None) -> str:
    """Round 3: collect -> sort -> emit.

    The two scratch lines cost ~20 tokens but are paid at most once per episode (the
    evaluator stops counting tokens at the first agent that solves), while they make the
    sort materially more reliable for a 0.6B policy.  `corrupt=True` produces a plausible
    adjacent-swap mistake, used *as context only* for recovery examples.
    """
    gathered = [own] + list(received)
    ordered = sorted(gathered)
    if corrupt and len(ordered) >= 2 and rng is not None:
        cand = [j for j in range(len(ordered) - 1) if ordered[j] != ordered[j + 1]]
        if cand:
            j = rng.choice(cand)
            ordered = list(ordered)
            ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]
    return (
        "nums: " + " ".join(str(x) for x in gathered) + "\n"
        "sorted: " + " ".join(str(x) for x in ordered) + "\n"
        "#### [" + ", ".join(str(x) for x in ordered) + "]"
    )


def render_prompt(tok, history: list[dict]) -> str:
    """Exactly the evaluator's prompt construction (incl. the empty <think> block)."""
    return tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def obs_turn(ep: SwarmCommEpisode, idx: int, obs: str) -> dict:
    """Exactly the evaluator's tool-result turn, including the unread notification."""
    unread_n = len(ep.inboxes[ep.names[idx]])
    notif = f" [unread={unread_n}]" if unread_n > 0 else ""
    return {"role": "user", "content": f"OBS: {obs}{notif}"}


def build_expert_records(tok, problems: list[dict], p_retry: float, rng: random.Random) -> list[dict]:
    """Roll the scripted expert through the *real* environment and emit (prompt, target) pairs.

    One record per (agent, turn): that matches the generation-time distribution exactly,
    because Qwen3's template re-renders past assistant turns without their <think> block.
    """
    records: list[dict] = []
    for prob in problems:
        ep = SwarmCommEpisode(prob)
        hist = [
            [
                {"role": "system", "content": ep.system_prompt(i)},
                {"role": "user", "content": ep.user_prompt(i)},
            ]
            for i in range(ep.n)
        ]
        received: list[list[int]] = [[] for _ in range(ep.n)]

        # round 1 -- broadcast own integer
        for i in range(ep.n):
            tgt = broadcast_text(ep.nums[i])
            records.append({"prompt": render_prompt(tok, hist[i]), "target": tgt, "turn": "broadcast"})
            obs, _ = ep.step(i, tgt)
            hist[i].append({"role": "assistant", "content": tgt})
            hist[i].append(obs_turn(ep, i, obs))

        # round 2 -- read the inbox
        for i in range(ep.n):
            records.append({"prompt": render_prompt(tok, hist[i]), "target": READ_TEXT, "turn": "read"})
            obs, _ = ep.step(i, READ_TEXT)
            received[i] = parse_obs_numbers(obs)
            hist[i].append({"role": "assistant", "content": READ_TEXT})
            hist[i].append(obs_turn(ep, i, obs))

        # round 3 -- every agent submits (the evaluator checks agents in order, so N agents
        # submitting gives the team N independent chances at S=1 for near-zero extra cost)
        for i in range(ep.n):
            good = submit_text(ep.nums[i], received[i])
            records.append({"prompt": render_prompt(tok, hist[i]), "target": good, "turn": "submit"})

        # round 4 -- recovery: "my submission was not accepted (OBS: IDLE), re-derive".
        # The corrupted turn is context only; loss lands solely on the corrected retry.
        if rng.random() < p_retry:
            i = rng.randrange(ep.n)
            bad = submit_text(ep.nums[i], received[i], corrupt=True, rng=rng)
            retry_hist = list(hist[i]) + [
                {"role": "assistant", "content": bad},
                {"role": "user", "content": "OBS: IDLE"},
            ]
            records.append({
                "prompt": render_prompt(tok, retry_hist),
                "target": submit_text(ep.nums[i], received[i]),
                "turn": "retry",
            })
    return records


# ======================================================================================
# Model plumbing
# ======================================================================================

def load_policy(adapter_dir: Path | None, lora_r: int, lora_alpha: int, lora_dropout: float):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = True

    from peft import LoraConfig, PeftModel, get_peft_model

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
        print(f"[policy] resumed LoRA adapter from {adapter_dir}")
    else:
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)
        print(f"[policy] fresh LoRA r={lora_r} alpha={lora_alpha}")

    # Keep trainable LoRA params in fp32 (bf16 base) for stable Adam updates.
    n_train = 0
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            n_train += p.numel()
    print(f"[policy] trainable params: {n_train/1e6:.2f}M")
    return model, tok


def core_lm(model):
    """Unwrap PEFT to the Qwen3ForCausalLM that owns `.model` (decoder) and `.lm_head`."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not (hasattr(base, "model") and hasattr(base, "lm_head")):
        raise RuntimeError(f"unexpected model layout: {type(base)}")
    return base


def token_logprobs(model, batch: list[tuple[list[int], list[int]]], logit_chunk: int = 2048) -> torch.Tensor:
    """Per-token log p(generated token | prefix) for a left-padded microbatch.

    Only hidden states at positions that *predict a sampled token* are pushed through
    lm_head, which keeps the vocab-sized tensor tiny (|generated| rows, not |sequence|).
    Returns a flat tensor ordered by (sequence, position).
    """
    dev = next(model.parameters()).device
    seqs = [p + g for p, g in batch]
    gen_lens = [len(g) for _, g in batch]
    L = max(len(s) for s in seqs)
    G = max(gen_lens)

    input_ids = torch.full((len(seqs), L), EOS_ID, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):  # left padding: every sequence ends on its last sampled token
        input_ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        attn[i, L - len(s):] = 1
    input_ids, attn = input_ids.to(dev), attn.to(dev)

    base = core_lm(model)
    hs = base.model(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state

    # column c of the tail predicts the token at absolute position L-G+c
    h_tail = hs[:, L - G - 1: L - 1, :]
    tgt = torch.full((len(seqs), G), -1, dtype=torch.long)
    for i, (_, g) in enumerate(batch):
        tgt[i, G - len(g):] = torch.tensor(g, dtype=torch.long)
    tgt = tgt.to(dev)
    mask = tgt >= 0

    h_flat = h_tail[mask]                       # (M, H)
    t_flat = tgt[mask]                          # (M,)
    outs = []
    for s in range(0, h_flat.shape[0], logit_chunk):
        logits = base.lm_head(h_flat[s: s + logit_chunk]).float()
        outs.append(torch.log_softmax(logits, dim=-1).gather(-1, t_flat[s: s + logit_chunk, None]).squeeze(-1))
    return torch.cat(outs, dim=0)


def microbatches(items: list, max_seqs: int, max_gen_tokens: int):
    """Group by similar length to limit padding; cap sequences and sampled tokens per step."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]) + len(items[i]["gen_ids"]))
    cur: list[int] = []
    cur_gen = 0
    for i in order:
        g = len(items[i]["gen_ids"])
        if cur and (len(cur) >= max_seqs or cur_gen + g > max_gen_tokens):
            yield [items[j] for j in cur]
            cur, cur_gen = [], 0
        cur.append(i)
        cur_gen += g
    if cur:
        yield [items[j] for j in cur]


# ======================================================================================
# Stage 1 -- behaviour-cloning warm start
# ======================================================================================

def run_sft(model, tok, args, log) -> None:
    rng = random.Random(args.seed)
    seeds = [TRAIN_SEED_BASE + 7919 * k for k in range(args.sft_problems)]
    problems: list[dict] = []
    for k, sd in enumerate(seeds):
        n = TRAIN_AGENT_COUNTS[k % len(TRAIN_AGENT_COUNTS)]
        assert sd not in RESERVED_SEEDS
        problems.extend(make_problems(1, n, seed_offset=sd))
    records = build_expert_records(tok, problems, args.p_retry, rng)
    rng.shuffle(records)

    items = []
    for r in records:
        p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        g_ids = tok(r["target"], add_special_tokens=False)["input_ids"] + [EOS_ID]
        items.append({"prompt_ids": p_ids, "gen_ids": g_ids, "turn": r["turn"]})
    print(f"[sft] {len(problems)} problems -> {len(items)} masked (prompt,target) pairs")
    print(f"[sft] turn mix: " + json.dumps({t: sum(1 for i in items if i['turn'] == t) for t in
                                            ('broadcast', 'read', 'submit', 'retry')}))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr, weight_decay=0.0, betas=(0.9, 0.95))
    model.train()

    batches = list(microbatches(items, args.sft_batch_seqs, args.sft_batch_gen_tokens))
    total = len(batches) * args.sft_epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.sft_lr, total_steps=max(total, 1), pct_start=0.1, anneal_strategy="cos"
    )
    step = 0
    t0 = time.time()
    for ep in range(args.sft_epochs):
        random.Random(args.seed + ep).shuffle(batches)
        for mb in batches:
            lp = token_logprobs(model, [(b["prompt_ids"], b["gen_ids"]) for b in mb])
            loss = -lp.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == 1:
                print(f"[sft] step {step}/{total} loss {loss.item():.4f} "
                      f"ppl {torch.exp(-lp.mean()).item():.3f} lr {sched.get_last_lr()[0]:.2e} "
                      f"({time.time()-t0:.0f}s)")
            if time.time() - t0 > args.max_seconds:
                print("[sft] wall-clock budget reached, stopping early")
                log["sft"] = {"steps": step, "truncated": True, "final_loss": loss.item()}
                return
    log["sft"] = {"steps": step, "truncated": False, "final_loss": loss.item(),
                  "problems": len(problems), "pairs": len(items), "seconds": round(time.time() - t0, 1)}


# ======================================================================================
# Stage 2 -- Team-Relative GRPO
# ======================================================================================

class TeamAttempt:
    """One independent team rollout: N agents, shared policy, decentralized tool calls."""

    def __init__(self, prob: dict, group: int):
        self.ep = SwarmCommEpisode(prob)
        self.group = group
        self.hist = [
            [
                {"role": "system", "content": self.ep.system_prompt(i)},
                {"role": "user", "content": self.ep.user_prompt(i)},
            ]
            for i in range(self.ep.n)
        ]
        self.turns: list[dict] = []
        self.team_tokens = 0

    @property
    def reward(self) -> float:
        s = 1.0 if self.ep.solved else 0.0
        allowance = self.ep.n * PER_AGENT_BUDGET
        return s * (1.0 - LAMBDA_TOK * min(1.0, self.team_tokens / max(allowance, 1)))


def cut_generation(row: torch.Tensor) -> list[int]:
    """Sampled action = generated tokens up to and including the first end-of-turn token."""
    ids = row.tolist()
    for j, t in enumerate(ids):
        if t in (151645, 151643):
            return ids[: j + 1]
    return ids


@torch.no_grad()
def rollout_teams(model, tok, teams: list[TeamAttempt], max_rounds: int, max_new_tokens: int,
                  temperature: float) -> None:
    """Decentralized asynchronous rollout, mirroring the evaluator's loop exactly."""
    dev = next(model.parameters()).device
    model.eval()
    for _rnd in range(max_rounds):
        active = [t for t in teams if not t.ep.solved]
        if not active:
            break
        slots = [(t, i) for t in active for i in range(t.ep.n)]
        prompts = [render_prompt(tok, t.hist[i]) for t, i in slots]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            pad_token_id=EOS_ID,
        )
        plen = enc["input_ids"].shape[1]
        prompt_ids = [enc["input_ids"][k][enc["attention_mask"][k] == 1].tolist() for k in range(len(slots))]

        by_team: dict[int, list[tuple[int, int]]] = {}
        for k, (t, i) in enumerate(slots):
            by_team.setdefault(id(t), []).append((k, i))

        for t in active:
            for k, i in by_team[id(t)]:
                row = out[k, plen:]
                # token accounting identical to the evaluator (non-EOS tokens in the span)
                t.team_tokens += int((row != EOS_ID).sum().item())
                gen_ids = cut_generation(row)
                text = tok.decode(row, skip_special_tokens=True).strip()
                obs, done = t.ep.step(i, text)
                t.hist[i].append({"role": "assistant", "content": text})
                t.hist[i].append(obs_turn(t.ep, i, obs))
                t.turns.append({"prompt_ids": prompt_ids[k], "gen_ids": gen_ids, "agent": i})
                if done:
                    break  # evaluator stops the round at the first solver


def grpo_step(model, tok, args, step: int) -> dict:
    """One Team-Relative GRPO update over B problems x G independent team attempts."""
    rng = random.Random(args.seed * 1000 + step)
    teams: list[TeamAttempt] = []
    for b in range(args.problems_per_step):
        n = rng.choice(TRAIN_AGENT_COUNTS)
        sd = TRAIN_SEED_BASE + 500_000 + rng.randrange(10_000_000)
        while sd in RESERVED_SEEDS:
            sd = TRAIN_SEED_BASE + 500_000 + rng.randrange(10_000_000)
        prob = make_problems(1, n, seed_offset=sd)[0]
        for _ in range(args.group_size):
            teams.append(TeamAttempt(prob, group=b))

    t_roll = time.time()
    rollout_teams(model, tok, teams, args.max_rounds, args.max_new_tokens, args.temperature)
    t_roll = time.time() - t_roll

    rewards = torch.tensor([t.reward for t in teams], dtype=torch.float32)
    solved = torch.tensor([1.0 if t.ep.solved else 0.0 for t in teams])
    tokens = torch.tensor([float(t.team_tokens) for t in teams])

    # ---- team-relative advantage: normalize within each problem's group of G attempts ----
    adv = torch.zeros_like(rewards)
    live_groups = 0
    for b in range(args.problems_per_step):
        sel = torch.tensor([j for j, t in enumerate(teams) if t.group == b])
        r = rewards[sel]
        if r.std(unbiased=False) < 1e-6:
            continue  # degenerate group: no relative signal, contributes nothing
        adv[sel] = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
        live_groups += 1

    items = []
    for j, t in enumerate(teams):
        a = float(adv[j])
        if a == 0.0:
            continue
        for turn in t.turns:
            items.append({"prompt_ids": turn["prompt_ids"], "gen_ids": turn["gen_ids"], "adv": a})

    stats = {
        "step": step,
        "teams": len(teams),
        "live_groups": live_groups,
        "solve_rate": round(float(solved.mean()), 4),
        "mean_reward": round(float(rewards.mean()), 4),
        "mean_team_tokens": round(float(tokens.mean()), 1),
        "rollout_s": round(t_roll, 1),
        "train_seqs": len(items),
    }
    if not items:
        stats.update({"loss": None, "note": "all groups degenerate -> no update"})
        return stats

    total_tokens = sum(len(i["gen_ids"]) for i in items)
    params = [p for p in model.parameters() if p.requires_grad]

    # behaviour-policy log-probs (frozen): the PPO/GRPO ratio denominator
    model.eval()
    for mb in microbatches(items, args.mb_seqs, args.mb_gen_tokens):
        with torch.no_grad():
            lp = token_logprobs(model, [(b["prompt_ids"], b["gen_ids"]) for b in mb])
        off = 0
        for b in mb:
            b["old_lp"] = lp[off: off + len(b["gen_ids"])].clone()
            off += len(b["gen_ids"])

    if args.kl_beta > 0.0:
        with torch.no_grad(), model.disable_adapter():  # LoRA off == reference policy
            for mb in microbatches(items, args.mb_seqs, args.mb_gen_tokens):
                lp = token_logprobs(model, [(b["prompt_ids"], b["gen_ids"]) for b in mb])
                off = 0
                for b in mb:
                    b["ref_lp"] = lp[off: off + len(b["gen_ids"])].clone()
                    off += len(b["gen_ids"])

    opt = args._opt
    model.train()
    loss_sum = 0.0
    kl_sum = 0.0
    clipfrac = 0.0
    nmb = 0
    for _mu in range(args.inner_epochs):
        random.Random(step).shuffle(items)
        for mb in microbatches(items, args.mb_seqs, args.mb_gen_tokens):
            new_lp = token_logprobs(model, [(b["prompt_ids"], b["gen_ids"]) for b in mb])
            old_lp = torch.cat([b["old_lp"] for b in mb]).to(new_lp.device)
            a = torch.cat([
                torch.full((len(b["gen_ids"]),), b["adv"], device=new_lp.device) for b in mb
            ])
            ratio = torch.exp(new_lp - old_lp)
            unclipped = ratio * a
            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * a
            pg = -torch.min(unclipped, clipped).sum() / total_tokens
            loss = pg
            if args.kl_beta > 0.0:
                ref_lp = torch.cat([b["ref_lp"] for b in mb]).to(new_lp.device)
                d = ref_lp - new_lp
                kl = (torch.exp(d) - d - 1.0).sum() / total_tokens  # k3 estimator
                loss = loss + args.kl_beta * kl
                kl_sum += float(kl)
            loss.backward()
            loss_sum += float(pg)
            clipfrac += float((unclipped > clipped).float().mean())
            nmb += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    stats.update({
        "loss": round(loss_sum, 5),
        "kl": round(kl_sum, 6),
        "clipfrac": round(clipfrac / max(nmb, 1), 4),
        "adv_abs_mean": round(float(adv.abs().mean()), 4),
    })
    return stats


# ======================================================================================
# Dev evaluation (model selection) -- N=4 only, N=6 stays held out
# ======================================================================================

def dev_eval(model, tok, n_problems: int) -> dict:
    model.eval()
    probs = make_problems(n_problems, 4, seed_offset=DEV_SEED_BASE)
    res = evaluate_checkpoint(model, tok, probs)
    model.train()
    return {k: res[k] for k in ("solve_rate", "mean_team_reward", "mean_team_tokens",
                                "mean_messages", "mean_broadcasts")}


# ======================================================================================
# Driver
# ======================================================================================

def save_adapter(model, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    print(f"[ckpt] saved adapter -> {path}")


def selftest(args) -> None:
    """GPU-free-ish sanity check of env parity, the expert protocol and the reward."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok.eos_token_id == EOS_ID, (tok.eos_token_id, EOS_ID)

    for n in (3, 4, 5, 6):
        prob = make_problems(1, n, seed_offset=TRAIN_SEED_BASE)[0]
        ep = SwarmCommEpisode(prob)
        toks = 0
        received = [[] for _ in range(n)]
        for i in range(n):
            t = broadcast_text(ep.nums[i])
            toks += len(tok(t, add_special_tokens=False)["input_ids"])
            ep.step(i, t)
        assert ep.messages_sent == n and ep.broadcasts_sent == n, (ep.messages_sent, ep.broadcasts_sent)
        for i in range(n):
            toks += len(tok(READ_TEXT, add_special_tokens=False)["input_ids"])
            obs, _ = ep.step(i, READ_TEXT)
            received[i] = parse_obs_numbers(obs)
            assert sorted(received[i] + [ep.nums[i]]) == ep.target, (received[i], ep.target)
        sub = submit_text(ep.nums[0], received[0])
        sub_t = len(tok(sub, add_special_tokens=False)["input_ids"])
        toks += sub_t
        obs, done = ep.step(0, sub)
        assert done and ep.solved, (obs, sub)
        allowance = n * PER_AGENT_BUDGET
        r = 1.0 * (1.0 - LAMBDA_TOK * min(1.0, toks / allowance))
        print(f"[selftest] N={n}: expert solves; team_tokens={toks} (submit={sub_t}) "
              f"allowance={allowance} R={r:.4f}")
        assert sub_t < 96, "submit turn must fit in the evaluator's max_new_tokens budget"

    probs = make_problems(4, 4, seed_offset=TRAIN_SEED_BASE)
    recs = build_expert_records(tok, probs, p_retry=1.0, rng=random.Random(0))
    kinds = {}
    for r in recs:
        kinds[r["turn"]] = kinds.get(r["turn"], 0) + 1
    print(f"[selftest] expert records for 4 problems: {kinds}")
    ex = [r for r in recs if r["turn"] == "retry"][0]
    print("[selftest] retry prompt tail:\n" + ex["prompt"][-600:])
    print("[selftest] retry target:\n" + ex["target"])
    print("[selftest] OK")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["selftest", "sft", "grpo", "eval"], required=True)
    p.add_argument("--ckpt-dir", default="/cache/hf/s3swarm/ckpt")
    p.add_argument("--log-out", default=str(HERE / "train_log.json"))
    p.add_argument("--max-seconds", type=float, default=700.0)
    p.add_argument("--seed", type=int, default=0)

    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.0)

    # SFT warm start
    p.add_argument("--sft-problems", type=int, default=600)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--sft-batch-seqs", type=int, default=48)
    p.add_argument("--sft-batch-gen-tokens", type=int, default=1600)
    p.add_argument("--p-retry", type=float, default=0.25)

    # GRPO
    p.add_argument("--grpo-steps", type=int, default=1000)
    p.add_argument("--problems-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--grpo-lr", type=float, default=3e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-beta", type=float, default=0.0)
    p.add_argument("--inner-epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--mb-seqs", type=int, default=48)
    p.add_argument("--mb-gen-tokens", type=int, default=1600)
    p.add_argument("--dev-every", type=int, default=8)
    p.add_argument("--dev-problems", type=int, default=8)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.stage == "selftest":
        selftest(args)
        return

    ck = Path(args.ckpt_dir)
    ck.mkdir(parents=True, exist_ok=True)
    state_path = ck / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"grpo_step": 0, "history": []}
    cur = ck / "current"
    resume_from = cur if (cur / "adapter_config.json").exists() else None

    t_start = time.time()
    log: dict = {"stage": args.stage, "args": {k: v for k, v in vars(args).items() if not k.startswith("_")}}

    if args.stage == "sft":
        model, tok = load_policy(None, args.lora_r, args.lora_alpha, args.lora_dropout)
        run_sft(model, tok, args, log)
        save_adapter(model, cur)
        save_adapter(model, ck / "sft")
        log["dev"] = dev_eval(model, tok, args.dev_problems)
        print("[sft] dev:", json.dumps(log["dev"]))
        state["sft_done"] = True
        state["grpo_step"] = 0
        state["best_dev"] = log["dev"]
        save_adapter(model, ck / "best")

    elif args.stage == "eval":
        if resume_from is None:
            raise SystemExit("no adapter at ckpt-dir/current")
        model, tok = load_policy(resume_from, args.lora_r, args.lora_alpha, args.lora_dropout)
        log["dev"] = dev_eval(model, tok, args.dev_problems)
        print("[eval] dev:", json.dumps(log["dev"]))

    else:  # grpo
        if resume_from is None:
            raise SystemExit("run --stage sft first (base policy scores 0 -> zero advantages)")
        model, tok = load_policy(resume_from, args.lora_r, args.lora_alpha, args.lora_dropout)
        params = [q for q in model.parameters() if q.requires_grad]
        args._opt = torch.optim.AdamW(params, lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
        opt_path = ck / "opt.pt"
        if opt_path.exists():
            try:
                args._opt.load_state_dict(torch.load(opt_path, map_location="cuda"))
                print("[grpo] resumed optimizer state")
            except Exception as e:  # noqa: BLE001
                print(f"[grpo] optimizer state ignored: {e}")

        best = state.get("best_dev") or {"solve_rate": -1.0, "mean_team_reward": -1.0}
        steps_done = 0
        step_times: list[float] = []
        run_hist = []
        while steps_done < args.grpo_steps:
            spent = time.time() - t_start
            budget = args.max_seconds
            est = (sum(step_times) / len(step_times)) if step_times else 60.0
            if spent + est + 45.0 > budget:
                print(f"[grpo] stopping: {spent:.0f}s spent, next step ~{est:.0f}s, budget {budget:.0f}s")
                break
            gstep = state["grpo_step"] + 1
            t0 = time.time()
            st = grpo_step(model, tok, args, gstep)
            step_times.append(time.time() - t0)
            st["step_s"] = round(step_times[-1], 1)
            state["grpo_step"] = gstep
            steps_done += 1
            print("[grpo] " + json.dumps(st))
            run_hist.append(st)

            if gstep % args.dev_every == 0:
                dv = dev_eval(model, tok, args.dev_problems)
                st["dev"] = dv
                print(f"[grpo] dev@{gstep}: " + json.dumps(dv))
                better = (dv["solve_rate"], dv["mean_team_reward"]) > (
                    best.get("solve_rate", -1.0), best.get("mean_team_reward", -1.0))
                if better:
                    best = dv
                    state["best_dev"] = dv
                    state["best_step"] = gstep
                    save_adapter(model, ck / "best")
                    print(f"[grpo] new best dev @ step {gstep}")

        save_adapter(model, cur)
        torch.save(args._opt.state_dict(), ck / "opt.pt")
        log["grpo"] = {"steps_this_run": steps_done, "total_steps": state["grpo_step"],
                       "history": run_hist, "best_dev": state.get("best_dev"),
                       "best_step": state.get("best_step")}

    log["seconds"] = round(time.time() - t_start, 1)
    state.setdefault("history", []).append(log)
    state_path.write_text(json.dumps(state, indent=2))
    Path(args.log_out).write_text(json.dumps(state, indent=2))
    print(f"[done] stage={args.stage} in {log['seconds']}s | grpo_step={state.get('grpo_step')}")


if __name__ == "__main__":
    main()
