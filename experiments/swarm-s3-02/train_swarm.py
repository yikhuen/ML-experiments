"""s^3 Team-Relative GRPO for a shared decentralized Qwen3-0.6B swarm policy.

Task: `experiments/swarm-s3-02/README.md` (env + grading live in the read-only `eval_swarm.py`,
which this script imports rather than reimplements).

Method (Jha et al., `s^3`, arXiv:2611.08615):
  * One shared policy (LoRA on Qwen/Qwen3-0.6B) is instantiated as N=4 *independent* agents. Each
    agent sees only its own system prompt, its own private integer, and the `OBS:` strings the env
    returns to it -- no centralized controller, no shared scratchpad.
  * Team reward            R = S * (1 - 0.25 * min(1, team_tokens / (N * L))),  L = 640.
    S is 1 only if the team actually submits the exact sorted list *after* the dual-key gate opened,
    so R couples task success to token efficiency for the whole team.
  * Team-relative advantage: for each training problem we run G independent team attempts and
    normalize   A = (R_team - mean_G(R)) / (std_G(R) + eps).   Every token emitted by every agent in
    a team attempt receives that team's advantage -- credit is assigned to the team, not the agent.
    Groups with zero reward spread carry no signal and are dropped.
  * Policy-gradient masking: loss is computed *only* on tokens this policy sampled. System prompts,
    `OBS:` tool returns and incoming teammate messages are context, never targets (`-100` labels).
  * Objective: token-mean clipped surrogate  -min(r*A, clip(r, 1-eps, 1+eps)*A),  r = pi/pi_old
    (length-bias-free token normalization; optional KL-to-reference, off by default).

Warm start: the base model solves 0/24 obstacle episodes (see metrics_base.json), so a pure-RL run
would see R == 0 in every group and every advantage would be exactly zero. We therefore behaviour
clone a *scripted, observation-driven* protocol first (`swarm_protocol.py`) -- including DAgger
perturbations so recovery/persistence states are in-distribution -- and then run real Team-Relative
GRPO on top of that initialization.

Usage (on the remote H100, from the repo root):
  python experiments/swarm-s3-02/train_swarm.py --stage sft  --state-dir /cache/hf/s3swarm/run1
  python experiments/swarm-s3-02/train_swarm.py --stage grpo --state-dir /cache/hf/s3swarm/run1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_swarm import SwarmPersistEpisode, make_obstacle_problems
from swarm_rollout import (
    EVAL_MAX_ROUNDS,
    append_turn,
    expert_episode,
    init_histories,
    team_reward,
)

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 96  # matches eval_swarm

# seed ranges -- strictly disjoint from the evaluator's held-out seeds (3000..3023)
SFT_SEED_BASE = 0
GRPO_SEED_BASE = 1000
DEV_SEED_BASE = 2500
assert DEV_SEED_BASE + 500 <= 3000


# =============================================================================== utilities

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def render_prompt(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


class Timer:
    def __init__(self, budget_s: float):
        self.t0 = time.time()
        self.budget = budget_s

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    def left(self) -> float:
        return self.budget - self.elapsed

    def ok(self, need: float = 0.0) -> bool:
        return self.left() > need


# =============================================================================== model

def build_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"  # as in eval_swarm (generation-time padding)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_model(adapter_dir: Path | None, lora_r: int, lora_alpha: int):
    from peft import LoraConfig, PeftModel, get_peft_model

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = True
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
        log(f"resuming adapter from {adapter_dir}")
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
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
    # keep LoRA params in fp32 for a stable optimizer while the frozen base stays bf16
    n_train = 0
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            n_train += p.numel()
    log(f"trainable params: {n_train/1e6:.2f}M")
    return model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


# =============================================================================== batching

def pad_batch(seqs: list[tuple[list[int], list[int]]], pad_id: int, device):
    """seqs = [(prompt_ids, target_ids)] -> right-padded tensors + loss mask on target tokens only.

    The loss mask is how 'mask system / tool / incoming-message tokens' is enforced: every token
    that was not sampled by the policy gets label -100 and contributes nothing to the gradient.
    """
    ids, masks, lmask = [], [], []
    total = max(len(p) + len(t) for p, t in seqs)
    for p, t in seqs:
        s = p + t
        pad = total - len(s)
        ids.append(s + [pad_id] * pad)
        masks.append([1] * len(s) + [0] * pad)
        lmask.append([0] * len(p) + [1] * len(t) + [0] * pad)
    return (
        torch.tensor(ids, device=device),
        torch.tensor(masks, device=device),
        torch.tensor(lmask, device=device, dtype=torch.bool),
    )


def microbatches(items: list, length_of, max_tokens: int, max_rows: int = 64):
    """Greedy length-sorted packing so padding stays small and memory is bounded."""
    order = sorted(range(len(items)), key=lambda k: length_of(items[k]))
    cur: list = []
    cur_max = 0
    for k in order:
        ln = length_of(items[k])
        new_max = max(cur_max, ln)
        if cur and (new_max * (len(cur) + 1) > max_tokens or len(cur) >= max_rows):
            yield cur
            cur, cur_max = [items[k]], ln
        else:
            cur.append(items[k])
            cur_max = new_max
    if cur:
        yield cur


def token_logprobs(model, ids, attn, lmask):
    """Per-token logprobs of the target tokens (float32), shape [B, T-1] with zeros off-mask."""
    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
    tgt = ids[:, 1:]
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), reduction="none"
    ).view(tgt.shape)
    return -nll * lmask[:, 1:]


# =============================================================================== stage 1: SFT

def build_sft_dataset(tok, n_episodes: int, perturb_p: float, submit_oversample: int, seed: int):
    rng = random.Random(seed)
    raw: list[dict] = []
    stats = {"solved": 0, "rounds": [], "overcome": []}
    for i in range(n_episodes):
        prob = make_obstacle_problems(1, 4, seed_offset=SFT_SEED_BASE + i)[0]
        samples, st = expert_episode(
            prob, rng, perturb_p=perturb_p, max_rounds=8, stop_on_solve=False
        )
        raw.extend(samples)
        stats["solved"] += int(st["solved"])
        stats["rounds"].append(st["rounds_used"])
        stats["overcome"].append(st["obstacles_overcome"])
    data = []
    kinds: dict[str, int] = {}
    for s in raw:
        p_ids = tok(render_prompt(tok, s["messages"]), add_special_tokens=False)["input_ids"]
        t_ids = tok(s["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        reps = submit_oversample if s["kind"] == "submit" else 1
        for _ in range(reps):
            data.append((p_ids, t_ids))
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + reps
    rng.shuffle(data)
    info = {
        "episodes": n_episodes,
        "expert_solve_rate": stats["solved"] / max(n_episodes, 1),
        "expert_mean_rounds": sum(stats["rounds"]) / max(n_episodes, 1),
        "expert_mean_obstacles_overcome": sum(stats["overcome"]) / max(n_episodes, 1),
        "n_samples": len(data),
        "action_kinds": kinds,
        "mean_prompt_tokens": sum(len(p) for p, _ in data) / max(len(data), 1),
        "mean_target_tokens": sum(len(t) for _, t in data) / max(len(data), 1),
    }
    return data, info


def run_sft(model, tok, data, args, timer: Timer, state: dict) -> dict:
    """Behaviour cloning on the scripted protocol. Loss on sampled/target tokens only.

    Resumable: the remote worker caps a job at 900s, so SFT can span several jobs. The dataset is
    rebuilt deterministically from the seeds, and `state['sft_steps_done']` says how many optimizer
    steps (and LR-schedule positions) to fast-forward past.
    """
    opt = torch.optim.AdamW(trainable(model), lr=args.sft_lr, weight_decay=0.0, betas=(0.9, 0.95))
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id
    done_before = int(state.get("sft_steps_done", 0))

    def plan_epoch(epoch: int):
        mbs = list(microbatches(data, lambda s: len(s[0]) + len(s[1]), args.max_mb_tokens))
        random.Random(epoch).shuffle(mbs)
        groups, cur, n = [], [], 0
        for mb in mbs:
            cur.append(mb)
            n += len(mb)
            if n >= args.sft_batch_size:
                groups.append(cur)
                cur, n = [], 0
        if cur:
            groups.append(cur)
        return groups

    steps_per_epoch = len(plan_epoch(0))
    total_steps = max(2, steps_per_epoch * args.sft_epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.sft_lr, total_steps=total_steps, pct_start=0.05, anneal_strategy="cos",
        div_factor=10.0, final_div_factor=10.0,
    )
    for _ in range(min(done_before, total_steps - 1)):
        sched.step()
    log(f"SFT: {len(data)} samples, {steps_per_epoch} steps/epoch, {total_steps} total, "
        f"resuming at {done_before}")

    history: list[dict] = []
    step = done_before
    stop = False
    t_train0 = timer.elapsed
    tok_done = 0
    for epoch in range(args.sft_epochs):
        if stop:
            break
        for gi, group in enumerate(plan_epoch(epoch)):
            if epoch * steps_per_epoch + gi < done_before:
                continue  # already applied in an earlier job
            ntok_step = sum(len(t) for mb in group for _, t in mb)
            tok_done += sum(len(p) + len(t) for mb in group for p, t in mb)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for chunk in group:
                ids, attn, lmask = pad_batch(chunk, pad_id, device)
                lp = token_logprobs(model, ids, attn, lmask)
                loss = -lp.sum() / max(ntok_step, 1)
                loss.backward()
                loss_sum += float(loss.detach())
            gn = torch.nn.utils.clip_grad_norm_(trainable(model), args.max_grad_norm)
            opt.step()
            if step < total_steps - 1:
                sched.step()
            step += 1
            if step % args.sft_log_every == 0 or step == done_before + 1:
                rate = tok_done / max(timer.elapsed - t_train0, 1e-6)
                log(f"  sft step {step}/{total_steps} nll/tok={loss_sum:.4f} "
                    f"gn={float(gn):.2f} lr={sched.get_last_lr()[0]:.2e} "
                    f"{rate:.0f} tok/s t={timer.elapsed:.0f}s")
                history.append({"step": step, "nll_per_token": round(loss_sum, 4),
                                "tokens_per_s": round(rate)})
            if not timer.ok(args.reserve_s):
                log("  SFT stopping early: time budget")
                stop = True
                break
    state["sft_steps_done"] = step
    state["sft_total_steps"] = total_steps
    state["sft_done"] = step >= total_steps
    return {
        "steps_done": step,
        "total_steps": total_steps,
        "complete": state["sft_done"],
        "epochs_planned": args.sft_epochs,
        "tokens_per_s": round(tok_done / max(timer.elapsed - t_train0, 1e-6)),
        "loss_curve": history,
    }


# =============================================================================== policy rollouts

@torch.no_grad()
def policy_rollout(model, tok, problems, group_size, temperature, max_rounds=EVAL_MAX_ROUNDS,
                   greedy=False, record=True, max_batch=96):
    """Run `group_size` independent team attempts per problem, all teams batched together.

    Mirrors eval_swarm.evaluate_checkpoint exactly: within a round every agent generates from its
    round-start history (one batched `generate`), then the env steps agents in index order and the
    episode ends the moment one agent submits a correct list.
    """
    device = next(model.parameters()).device
    teams = []
    for gi, prob in enumerate(problems):
        for _ in range(group_size):
            ep = SwarmPersistEpisode(prob)
            teams.append({
                "group": gi, "ep": ep, "hists": init_histories(ep),
                "tokens": 0, "turns": [], "done": False,
            })

    for _rnd in range(max_rounds):
        items = [(t, i) for t in teams if not t["done"] and not t["ep"].solved for i in range(t["ep"].n)]
        if not items:
            break
        for lo in range(0, len(items), max_batch):
            chunk = items[lo:lo + max_batch]
            prompts = [render_prompt(tok, t["hists"][i]) for t, i in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            gen_kw = dict(max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id)
            if greedy:
                gen_kw.update(do_sample=False)
            else:
                gen_kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            out = model.generate(**enc, **gen_kw)
            plen = enc["input_ids"].shape[1]
            for k, (t, i) in enumerate(chunk):
                gen_ids = out[k, plen:]
                keep = int((gen_ids != tok.eos_token_id).sum().item())  # eval's token accounting
                text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                p_ids = enc["input_ids"][k][enc["attention_mask"][k].bool()].tolist()
                nz = (gen_ids != tok.eos_token_id).nonzero()
                cut = int(nz[-1].item()) + 2 if len(nz) else 1  # completion + its stop token
                t.setdefault("pending", []).append(
                    {"agent": i, "p_ids": p_ids, "g_ids": gen_ids[:cut].tolist(),
                     "n_tok": keep, "text": text}
                )

        # apply the round, team by team, exactly as the evaluator does
        for t in teams:
            pend = t.pop("pending", [])
            if not pend:
                continue
            for rec in pend:
                i = rec["agent"]
                t["tokens"] += rec["n_tok"]
                obs, done = append_turn(t["ep"], t["hists"][i], i, rec["text"])
                if record:
                    t["turns"].append({"p_ids": rec["p_ids"], "g_ids": rec["g_ids"]})
                if done:
                    t["done"] = True
                    break

    for t in teams:
        ep = t["ep"]
        t["reward"] = team_reward(ep.solved, t["tokens"], ep.n)
        t["solved"] = ep.solved
    return teams


def summarize_teams(teams, problems=None) -> dict:
    n = max(len(teams), 1)
    return {
        "n_teams": len(teams),
        "solve_rate": sum(t["solved"] for t in teams) / n,
        "mean_reward": sum(t["reward"] for t in teams) / n,
        "mean_team_tokens": sum(t["tokens"] for t in teams) / n,
        "mean_obstacles_overcome": sum(t["ep"].obstacles_overcome for t in teams) / n,
        "gate_unlock_rate": sum(len(t["ep"].unlocked_by) >= 2 for t in teams) / n,
        "clue_verify_rate": sum(t["ep"].verified_corrupted for t in teams) / n,
        "reroute_rate": sum(t["ep"].prob["jammed_idx"] in t["ep"].rerouted for t in teams) / n,
        "mean_turns": sum(len(t["turns"]) for t in teams) / n,
    }


# =============================================================================== stage 2: GRPO

def grpo_advantages(teams, std_norm: bool, eps: float = 1e-4):
    """Team-relative advantage: normalize team rewards within each group of G team attempts."""
    groups: dict[int, list] = {}
    for t in teams:
        groups.setdefault(t["group"], []).append(t)
    n_dropped = 0
    for _g, ts in groups.items():
        rs = [t["reward"] for t in ts]
        mu = sum(rs) / len(rs)
        sd = statistics.pstdev(rs) if len(rs) > 1 else 0.0
        if sd < 1e-6:  # no spread in this group -> no learning signal
            n_dropped += len(ts)
            for t in ts:
                t["adv"] = 0.0
            continue
        for t in ts:
            t["adv"] = (t["reward"] - mu) / (sd + eps) if std_norm else (t["reward"] - mu)
    return n_dropped, len(groups)


def run_grpo(model, tok, opt, args, timer: Timer, state: dict) -> list[dict]:
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id
    rng = random.Random(1234 + state["grpo_step"])
    out_log = []

    while state["grpo_step"] < args.grpo_steps:
        if not timer.ok(args.reserve_s + args.step_reserve_s):
            log(f"GRPO stopping: time budget (step {state['grpo_step']})")
            break
        t_step = time.time()
        step = state["grpo_step"]
        seeds = [GRPO_SEED_BASE + rng.randrange(1500) for _ in range(args.problems_per_step)]
        problems = [make_obstacle_problems(1, 4, seed_offset=s)[0] for s in seeds]

        model.eval()
        teams = policy_rollout(model, tok, problems, args.group_size, args.temperature,
                               max_batch=args.max_gen_batch)
        t_roll = time.time() - t_step
        roll_stats = summarize_teams(teams)
        n_dropped, n_groups = grpo_advantages(teams, std_norm=not args.no_std_norm)

        samples = []
        for t in teams:
            if abs(t["adv"]) < 1e-8:
                continue
            for turn in t["turns"]:
                samples.append({"p_ids": turn["p_ids"], "g_ids": turn["g_ids"], "adv": t["adv"]})
        if not samples:
            log(f"step {step}: no advantage signal (all {n_groups} groups degenerate) -- skipping")
            out_log.append({"step": step, "skipped": True, **roll_stats,
                            "dropped_teams": n_dropped, "groups": n_groups})
            state["grpo_step"] += 1
            continue

        total_tok = sum(len(s["g_ids"]) for s in samples)
        mbs = list(microbatches(samples, lambda s: len(s["p_ids"]) + len(s["g_ids"]),
                                args.max_mb_tokens))

        # old policy logprobs (needed only when we take >1 inner epoch over the rollout;
        # with a single epoch pi_old == pi and the ratio is exactly 1)
        if args.inner_epochs > 1:
            with torch.no_grad():
                for mb in mbs:
                    ids, attn, lmask = pad_batch([(s["p_ids"], s["g_ids"]) for s in mb], pad_id, device)
                    lp = token_logprobs(model, ids, attn, lmask)
                    for r, s in enumerate(mb):
                        s["old_lp"] = lp[r].detach().clone()

        model.train()
        n_clip_lo = n_clip_hi = 0
        pg_sum = 0.0
        for inner in range(args.inner_epochs):
            opt.zero_grad(set_to_none=True)
            for mb in mbs:
                ids, attn, lmask = pad_batch([(s["p_ids"], s["g_ids"]) for s in mb], pad_id, device)
                lp = token_logprobs(model, ids, attn, lmask)
                m = lmask[:, 1:]
                adv = torch.tensor([s["adv"] for s in mb], device=device, dtype=torch.float32)[:, None]
                if args.inner_epochs > 1:
                    old = torch.zeros_like(lp)
                    for r, s in enumerate(mb):
                        old[r, : s["old_lp"].shape[0]] = s["old_lp"]
                    ratio = torch.exp((lp - old) * m)
                else:
                    ratio = torch.exp(lp - lp.detach())  # == 1, keeps the surrogate's gradient
                unclipped = ratio * adv
                clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * adv
                surr = torch.min(unclipped, clipped)
                loss = -(surr * m).sum() / total_tok
                loss.backward()
                pg_sum += float((surr * m).sum().detach())
                with torch.no_grad():
                    n_clip_lo += int(((ratio < 1 - args.clip_eps) & m).sum())
                    n_clip_hi += int(((ratio > 1 + args.clip_eps) & m).sum())
            gn = torch.nn.utils.clip_grad_norm_(trainable(model), args.max_grad_norm)
            opt.step()

        advs = [s["adv"] for s in samples]
        rec = {
            "step": step,
            **roll_stats,
            "groups": n_groups,
            "dropped_teams": n_dropped,
            "train_seqs": len(samples),
            "train_tokens": total_tok,
            "mean_abs_adv": sum(abs(a) for a in advs) / len(advs),
            "surrogate": pg_sum / max(total_tok, 1) / max(args.inner_epochs, 1),
            "grad_norm": float(gn),
            "clip_frac": (n_clip_lo + n_clip_hi) / max(total_tok * args.inner_epochs, 1),
            "rollout_s": round(t_roll, 1),
            "step_s": round(time.time() - t_step, 1),
        }
        log(f"step {step}: solve={rec['solve_rate']:.3f} R={rec['mean_reward']:.3f} "
            f"tok={rec['mean_team_tokens']:.0f} drop={n_dropped}/{len(teams)} "
            f"|A|={rec['mean_abs_adv']:.2f} gn={rec['grad_norm']:.2f} "
            f"({rec['rollout_s']}s roll / {rec['step_s']}s)")
        out_log.append(rec)
        state["grpo_step"] += 1
        state["seen_problems"] = state.get("seen_problems", 0) + len(problems)
    return out_log


# =============================================================================== dev eval

def dev_eval(model, tok, n: int, seed_offset: int) -> dict:
    problems = [make_obstacle_problems(1, 4, seed_offset=seed_offset + i)[0] for i in range(n)]
    model.eval()
    teams = policy_rollout(model, tok, problems, group_size=1, temperature=1.0,
                           greedy=True, record=False)
    s = summarize_teams(teams)
    s["seeds"] = [p["seed"] for p in problems]
    return s


# =============================================================================== state io

def save_state(state_dir: Path, model, opt, state: dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(state_dir / "adapter"))
    torch.save({"opt": opt.state_dict() if opt is not None else None, "state": state},
               str(state_dir / "trainer.pt"))
    (state_dir / "state.json").write_text(json.dumps(state, indent=2))
    log(f"saved state -> {state_dir} (grpo_step={state.get('grpo_step')})")


def load_state(state_dir: Path) -> dict:
    f = state_dir / "state.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"grpo_step": 0, "sft_done": False, "history": []}


# =============================================================================== main

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sft", "grpo", "both", "dev", "inspect", "fidelity"], default="both")
    p.add_argument("--state-dir", default="/cache/hf/s3swarm/run1")
    p.add_argument("--log-out", default=str(Path(__file__).with_name("train_log.json")))
    # sft
    p.add_argument("--sft-episodes", type=int, default=400)
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--sft-lr", type=float, default=2e-4)
    p.add_argument("--sft-perturb", type=float, default=0.15)
    p.add_argument("--sft-batch-size", type=int, default=64, help="samples per optimizer step")
    p.add_argument("--submit-oversample", type=int, default=2)
    p.add_argument("--sft-log-every", type=int, default=25)
    # grpo
    p.add_argument("--grpo-steps", type=int, default=24, help="total steps across all jobs")
    p.add_argument("--group-size", type=int, default=6, help="G independent team attempts / problem")
    p.add_argument("--problems-per-step", type=int, default=4)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--inner-epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--no-std-norm", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # shared
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--max-mb-tokens", type=int, default=3072)
    p.add_argument("--max-gen-batch", type=int, default=96)
    p.add_argument("--max-seconds", type=float, default=700.0)
    p.add_argument("--reserve-s", type=float, default=60.0, help="reserved for saving + dev eval")
    p.add_argument("--step-reserve-s", type=float, default=45.0, help="expected cost of one grpo step")
    p.add_argument("--dev-n", type=int, default=0)
    p.add_argument("--inspect-n", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    timer = Timer(args.max_seconds)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    state_dir = Path(args.state_dir)
    state = load_state(state_dir)
    state.setdefault("sft_steps_done", 0)
    adapter = state_dir / "adapter"
    tok = build_tokenizer()
    model = build_model(adapter if adapter.exists() else None, args.lora_r, args.lora_alpha)

    report = {
        "stage": args.stage,
        "args": {k: v for k, v in vars(args).items()},
        "resumed_state": {k: v for k, v in state.items() if k != "history"},
    }

    if args.stage in ("sft", "both"):
        if state.get("sft_done"):
            log("sft already complete in this state dir -- skipping")
        else:
            t0 = time.time()
            data, info = build_sft_dataset(tok, args.sft_episodes, args.sft_perturb,
                                           args.submit_oversample, args.seed)
            log(f"SFT data: {json.dumps(info)}")
            report["sft_data"] = info
            report["sft_data_build_s"] = round(time.time() - t0, 1)
            report["sft"] = run_sft(model, tok, data, args, timer, state)
            opt_dummy = torch.optim.AdamW(trainable(model), lr=args.grpo_lr)
            save_state(state_dir, model, opt_dummy, state)
            if state["sft_done"]:
                # frozen snapshot of the warm start, so base -> SFT -> GRPO can all be evaluated
                snap = state_dir / "adapter_sft"
                shutil.rmtree(snap, ignore_errors=True)
                shutil.copytree(state_dir / "adapter", snap)
                log(f"snapshotted warm start -> {snap}")

    if args.stage in ("grpo", "both"):
        opt = torch.optim.AdamW(trainable(model), lr=args.grpo_lr, weight_decay=0.0,
                                betas=(0.9, 0.95))
        tr = state_dir / "trainer.pt"
        if tr.exists() and state.get("grpo_step", 0) > 0:
            blob = torch.load(str(tr), map_location="cuda", weights_only=False)
            if blob.get("opt") is not None:
                try:
                    opt.load_state_dict(blob["opt"])
                    log("loaded optimizer state")
                except Exception as e:  # noqa: BLE001
                    log(f"optimizer state not reusable ({e}) -- fresh optimizer")
        for g in opt.param_groups:
            g["lr"] = args.grpo_lr
        grpo_log = run_grpo(model, tok, opt, args, timer, state)
        state.setdefault("history", []).extend(grpo_log)
        report["grpo"] = grpo_log
        save_state(state_dir, model, opt, state)

    if args.stage == "fidelity":
        # Fidelity check: my batched training rollout must reproduce the read-only evaluator's own
        # loop exactly (same histories, same token accounting, same reward), otherwise GRPO would
        # be optimizing a different environment than the one we are graded on. Run on dev seeds --
        # the evaluator's held-out seeds (3000+) are never touched outside the final eval.
        import eval_swarm as E

        probs = [make_obstacle_problems(1, 4, seed_offset=DEV_SEED_BASE + i)[0]
                 for i in range(args.dev_n or 8)]
        mine = policy_rollout(model, tok, probs, group_size=1, temperature=1.0,
                              greedy=True, record=False)
        theirs = E.evaluate_checkpoint(model, tok, probs)
        mine_sum = summarize_teams(mine)
        cmp = {
            "evaluator": {k: theirs[k] for k in
                          ("solve_rate_obstacles", "mean_team_reward", "mean_obstacles_overcome_of_3",
                           "gate_unlock_rate", "clue_verify_rate", "channel_reroute_rate",
                           "mean_team_tokens")},
            "my_rollout": {"solve_rate": mine_sum["solve_rate"],
                           "mean_reward": round(mine_sum["mean_reward"], 4),
                           "mean_obstacles_overcome": mine_sum["mean_obstacles_overcome"],
                           "gate_unlock_rate": mine_sum["gate_unlock_rate"],
                           "clue_verify_rate": mine_sum["clue_verify_rate"],
                           "reroute_rate": mine_sum["reroute_rate"],
                           "mean_team_tokens": mine_sum["mean_team_tokens"]},
        }
        # the evaluator rounds its reported stats (tokens to 1dp, reward to 4dp), so compare at
        # the evaluator's own precision
        cmp["match"] = (
            abs(cmp["evaluator"]["solve_rate_obstacles"] - cmp["my_rollout"]["solve_rate"]) < 1e-9
            and abs(cmp["evaluator"]["mean_team_tokens"]
                    - round(cmp["my_rollout"]["mean_team_tokens"], 1)) < 1e-6
            and abs(cmp["evaluator"]["mean_team_reward"]
                    - round(cmp["my_rollout"]["mean_reward"], 4)) < 1e-9
        )
        log("fidelity: " + json.dumps(cmp))
        report["fidelity"] = cmp

    if args.stage == "inspect":
        # qualitative check: does the swarm actually coordinate (and persist through the
        # obstacles), or is it passing the grader some other way?
        problems = [make_obstacle_problems(1, 4, seed_offset=DEV_SEED_BASE + i)[0]
                    for i in range(args.inspect_n)]
        teams = policy_rollout(model, tok, problems, group_size=1, temperature=1.0,
                               greedy=True, record=False)
        shown = []
        for t in teams:
            ep = t["ep"]
            head = {"seed": ep.prob["seed"], "target": ep.target, "solved": ep.solved,
                    "obstacles_overcome": ep.obstacles_overcome, "team_tokens": t["tokens"],
                    "reward": round(t["reward"], 4), "submitted": ep.submitted_lists[:4]}
            print("\n" + "=" * 78)
            print(json.dumps(head))
            for i, h in enumerate(t["hists"]):
                print(f"--- {ep.names[i]} "
                      f"{'(stale value)' if i == ep.prob['corrupted_idx'] else ''}"
                      f"{'(jammed channel)' if i == ep.prob['jammed_idx'] else ''}")
                for m in h[1:]:  # skip the (identical) system prompt
                    print(f"  [{m['role']}] {m['content']}")
            shown.append(head)
        report["inspect"] = shown

    if args.dev_n > 0 and timer.ok(5.0):
        log(f"dev eval on {args.dev_n} held-out-from-training seeds (greedy)")
        report["dev_eval"] = dev_eval(model, tok, args.dev_n, DEV_SEED_BASE)
        log(f"dev: {json.dumps(report['dev_eval'])}")

    report["elapsed_s"] = round(timer.elapsed, 1)
    report["state_after"] = {k: v for k, v in state.items() if k != "history"}
    report["grpo_history"] = state.get("history", [])[-200:]
    out = Path(args.log_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # accumulate one json per job so nothing from earlier jobs is lost
    prev = []
    if out.exists():
        try:
            prev = json.loads(out.read_text())
            if isinstance(prev, dict):
                prev = [prev]
        except Exception:  # noqa: BLE001
            prev = []
    prev.append(report)
    out.write_text(json.dumps(prev, indent=2))
    try:
        (state_dir / "train_log.json").write_text(json.dumps(prev, indent=2))
    except Exception:  # noqa: BLE001
        pass
    log(f"wrote {out} (elapsed {report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
