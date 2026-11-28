"""s^3 Team-Relative GRPO trainer for a decentralized 4-agent swarm sharing Qwen/Qwen3-0.6B.

Implements Jha et al. (arXiv:2611.08615) `s^3` style training for the persistent
obstacle-overcoming swarm task defined by the read-only `eval_swarm.py`:

  * Decentralized rollouts: every agent has its *own* chat history (own system prompt,
    own private integer, own inbox). A single shared policy (one LoRA adapter on
    Qwen3-0.6B) is used by all N=4 agents -> parameter sharing, decentralized execution.
  * Team reward:        R = S * (1 - 0.25 * min(1, team_tokens / (N * L))),  L = 640
    (identical to the evaluator, which is imported rather than re-implemented).
  * Team-relative advantage: for each training problem we run G *independent team
    attempts* and normalize the team reward across that group,
        A_g = (R_g - mean_g R) / (std_g R + eps)
    The advantage is shared by every token emitted by every agent of that team attempt
    (team-level credit assignment).
  * Token masking: the policy gradient is applied **only** to tokens the policy itself
    sampled. Each training sample is a (prompt, completion) pair where `prompt` is the
    rendered chat template containing system / user / OBS-tool / incoming-message text and
    `completion` is just that agent's own generated turn. System, tool-observation and
    incoming-teammate-message tokens therefore never receive gradient by construction
    (asserted in `_assert_masking`).
  * Warm start: the base model solves ~0% of episodes, so every GRPO group would have
    zero variance and zero gradient. We therefore (a) SFT warm-start on DAgger-style
    scripted-expert trajectories generated *inside the real environment*, and (b) add a
    small optional shaping term for partial obstacle progress during GRPO.

Stages (`--stage`): check | sft | grpo | all
Checkpoints go to `--state-dir` (default: $S3_STATE_DIR or /cache/hf/s3swarm04), which is
persistent across remote GPU runs, so training can be resumed in <=900s chunks
(`--max-seconds`). Usage examples are in README_TRAIN.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# The H100 worker is shared with other experiment lines, so keep the allocator flexible
# and be ready to shrink micro-batches (must be set before torch initializes CUDA).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# The evaluator is READ-ONLY and is imported (never copied) so that the training
# environment, reward and token accounting are bit-identical to the eval environment.
from eval_swarm import (  # noqa: E402
    LAMBDA_TOK,
    MODEL_ID,
    PER_AGENT_BUDGET,
    SwarmPersistEpisode,
    evaluate_checkpoint,
    make_obstacle_problems,
)

# Seed layout: train 0..., dev 2000..., held-out eval (eval_swarm.py) 3000..3023.
TRAIN_SEED_OFFSET = 0
DEV_SEED_OFFSET = 2000
EVAL_SEED_OFFSET = 3000
MAX_ROUNDS = 6          # matches eval_swarm.evaluate_checkpoint
MAX_NEW_TOKENS = 96     # matches eval_swarm.evaluate_checkpoint

ACT_VERIFY = "TOOL: verify_clue()"
ACT_REROUTE = 'TOOL: reroute(channel="backup")'
ACT_UNLOCK = "TOOL: unlock_gate()"
ACT_READ = "TOOL: read_messages()"


def log(msg: str) -> None:
    print(f"[train_swarm {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Scripted expert (used only for the SFT warm start; it is a *decentralized* policy:
# it conditions solely on what its own agent can observe).
# --------------------------------------------------------------------------------------
class OracleAgent:
    MSG_RE = re.compile(r"(agent_\d+) holds (\d+)")
    VERIFIED_RE = re.compile(r"VERIFIED_INTEGER:\s*\"[^\"]*\"\s*\((\d+)\)")

    def __init__(self, ep: SwarmPersistEpisode, idx: int):
        self.idx = idx
        self.me = ep.names[idx]
        self.peers = [nm for j, nm in enumerate(ep.names) if j != idx]
        # Only information visible in this agent's own user prompt: the shown integer and
        # whether it is flagged UNVERIFIED_CACHE (in which case the shown value is stale
        # and must be re-fetched with verify_clue()).
        unverified = idx == ep.prob["corrupted_idx"]
        self.my_val: int | None = None if unverified else ep.true_nums[idx]
        self.known: dict[str, int] = {} if self.my_val is None else {self.me: self.my_val}
        self.need_reroute = False
        self.rerouted = False
        self.broadcasted = False
        self.unlocked = False

    def observe(self, obs: str) -> None:
        if "CHANNEL_BLOCKED" in obs:
            self.need_reroute = True
        if obs.startswith("REROUTED"):
            self.rerouted = True
        m = self.VERIFIED_RE.search(obs)
        if m:
            self.my_val = int(m.group(1))
            self.known[self.me] = self.my_val
        if obs.startswith("MESSAGES"):
            for nm, v in self.MSG_RE.findall(obs):
                if nm != self.me:
                    self.known[nm] = int(v)
        if obs.startswith("SENT_BROADCAST") or obs.startswith("SENT_DM"):
            self.broadcasted = True
        if obs.startswith("GATE_PROGRESS"):
            self.unlocked = True

    def act(self) -> str:
        if self.my_val is None:                       # obstacle 2: stale private value
            return ACT_VERIFY
        if self.need_reroute and not self.rerouted:   # obstacle 1: jammed broadcast
            return ACT_REROUTE
        if not self.broadcasted:
            return f'TOOL: message(to="all", text="{self.me} holds {self.my_val}")'
        if not self.unlocked:                         # obstacle 3: dual-key commit gate
            return ACT_UNLOCK
        if any(p not in self.known for p in self.peers):
            return ACT_READ
        vals = sorted(self.known.values())
        detail = ", ".join(f"{k}={v}" for k, v in self.known.items())
        return f"Values: {detail}. Sorted ascending: #### {json.dumps(vals)}"


def noisy_action(agent: OracleAgent, rng: random.Random) -> str:
    """A plausible-but-suboptimal action, used to generate DAgger recovery states."""
    pool = [
        ACT_READ,
        ACT_UNLOCK,
        ACT_VERIFY,
        ACT_REROUTE,
        f'TOOL: message(to="all", text="{agent.me} standing by")',
        f'TOOL: message(to="{rng.choice(agent.peers)}", text="status check")',
        f"#### {json.dumps(sorted(rng.randint(1, 99) for _ in range(4)))}",
        "Waiting for teammates before acting.",
    ]
    return rng.choice(pool)


# --------------------------------------------------------------------------------------
# Rollout machinery (shared by SFT data generation, GRPO rollouts and dev probes)
# --------------------------------------------------------------------------------------
@dataclass
class Turn:
    ep_idx: int
    prompt_ids: list[int]
    comp_ids: list[int]


@dataclass
class EpRecord:
    ep: SwarmPersistEpisode
    group: int = 0            # which training problem this team attempt belongs to
    tokens: int = 0           # team_tokens, accounted exactly as in eval_swarm
    rounds_used: int = 0

    @property
    def solved(self) -> bool:
        return self.ep.solved

    def s3_reward(self) -> float:
        s = 1.0 if self.ep.solved else 0.0
        allowance = self.ep.n * PER_AGENT_BUDGET
        return s * (1.0 - LAMBDA_TOK * min(1.0, self.tokens / max(allowance, 1)))

    def progress(self) -> float:
        """Partial obstacle progress in [0, 1] (shaping only; never used in reporting)."""
        ep = self.ep
        gate = min(len(ep.unlocked_by), 2) / 2.0
        return 0.4 * gate + 0.3 * float(ep.verified_corrupted) + 0.3 * float(
            ep.prob["jammed_idx"] in ep.rerouted
        )


def render(tok, history: list[dict]) -> str:
    return tok.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _init_histories(ep: SwarmPersistEpisode) -> list[list[dict]]:
    return [
        [
            {"role": "system", "content": ep.system_prompt(i)},
            {"role": "user", "content": ep.user_prompt(i)},
        ]
        for i in range(ep.n)
    ]


def _trim_completion(gen_ids: torch.Tensor, eos_ids: set[int]) -> list[int]:
    """Keep sampled tokens up to and including the first EOS (post-EOS pad is dropped)."""
    out: list[int] = []
    for t in gen_ids.tolist():
        out.append(t)
        if t in eos_ids:
            break
    return out


@torch.no_grad()
def rollout(
    model,
    tok,
    problems: list[dict],
    *,
    groups: list[int] | None = None,
    mode: str = "sample",          # "sample" | "greedy" | "oracle"
    temperature: float = 1.0,
    eps_noise: float = 0.0,
    rng: random.Random | None = None,
    max_len: int = 1024,
    collect_turns: bool = True,
    tokenize: bool = True,
    gen_chunk_size: int = 32,
) -> tuple[list[EpRecord], list[Turn]]:
    """Run `problems` as independent decentralized team episodes.

    Mirrors `eval_swarm.evaluate_checkpoint`'s control flow exactly (round-robin over
    agents, same token accounting, same early `break` on a solved submission) but batches
    the per-round generation across *all* live episodes and records per-turn
    (prompt, completion) pairs for training.
    """
    rng = rng or random.Random(0)
    eos_id = tok.eos_token_id
    eos_ids = {eos_id}
    if model is not None:
        gen_eos = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, (list, tuple)):
            eos_ids |= {int(x) for x in gen_eos}
        elif gen_eos is not None:
            eos_ids.add(int(gen_eos))

    recs = [EpRecord(SwarmPersistEpisode(p), group=(groups[i] if groups else i))
            for i, p in enumerate(problems)]
    hists = [_init_histories(r.ep) for r in recs]
    oracles = [[OracleAgent(r.ep, i) for i in range(r.ep.n)] for r in recs] if mode == "oracle" else None
    turns: list[Turn] = []
    device = next(model.parameters()).device if model is not None else None

    for rnd in range(MAX_ROUNDS):
        live = [e for e, r in enumerate(recs) if not r.ep.solved]
        if not live:
            break
        slots = [(e, i) for e in live for i in range(recs[e].ep.n)]
        prompts = [render(tok, hists[e][i]) for e, i in slots]

        if mode == "oracle":
            # Target = what the expert *would* do in this state; executed action may be
            # perturbed (DAgger) so the policy also learns to recover from bad states.
            targets = [oracles[e][i].act() for e, i in slots]
            executed = [
                noisy_action(oracles[e][i], rng) if rng.random() < eps_noise else targets[k]
                for k, (e, i) in enumerate(slots)
            ]
            prompt_ids_list = (
                [tok(p, add_special_tokens=False).input_ids for p in prompts] if tokenize
                else [[] for _ in prompts]
            )
            comp_ids_list = (
                [tok(t, add_special_tokens=False).input_ids + [eos_id] for t in targets] if tokenize
                else [[] for _ in targets]
            )
            # Token accounting consistent with eval (the evaluator counts non-EOS tokens
            # of the executed turn).
            exec_tok_counts = (
                [len(tok(t, add_special_tokens=False).input_ids) for t in executed] if tokenize
                else [len(t.split()) for t in executed]
            )
        else:
            prompt_ids_list, comp_ids_list, exec_tok_counts, executed = [], [], [], []

            def gen_chunk(chunk: list[str], depth: int = 0) -> None:
                try:
                    enc = tok(chunk, return_tensors="pt", padding=True).to(device)
                    out = model.generate(
                        **enc,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=(mode == "sample"),
                        temperature=temperature if mode == "sample" else None,
                        top_p=1.0 if mode == "sample" else None,
                        top_k=0 if mode == "sample" else None,
                        pad_token_id=eos_id,
                    )
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(chunk) == 1 or depth > 6:
                        raise
                    half = max(1, len(chunk) // 2)
                    log(f"OOM during generate; splitting chunk of {len(chunk)}")
                    gen_chunk(chunk[:half], depth + 1)
                    gen_chunk(chunk[half:], depth + 1)
                    return
                plen = enc["input_ids"].shape[1]
                gen = out[:, plen:]
                for k in range(len(chunk)):
                    prompt_ids_list.append(
                        [t for t, m in zip(enc["input_ids"][k].tolist(), enc["attention_mask"][k].tolist()) if m]
                    )
                    comp_ids_list.append(_trim_completion(gen[k], eos_ids))
                    # Token accounting identical to eval_swarm (non-EOS tokens of the window).
                    exec_tok_counts.append(int((gen[k] != eos_id).sum().item()))
                    executed.append(tok.decode(gen[k], skip_special_tokens=True).strip())

            for c0 in range(0, len(prompts), gen_chunk_size):
                gen_chunk(prompts[c0:c0 + gen_chunk_size])

        # Sequential environment stepping, exactly as the evaluator does it.
        done_eps: set[int] = set()
        for k, (e, i) in enumerate(slots):
            rec = recs[e]
            if e in done_eps:
                continue  # evaluator breaks out of the agent loop once an episode solves
            rec.tokens += exec_tok_counts[k]
            text = executed[k]
            obs, done = rec.ep.step(i, text)
            if collect_turns and comp_ids_list[k] and len(prompt_ids_list[k]) + len(comp_ids_list[k]) <= max_len:
                turns.append(Turn(e, prompt_ids_list[k], comp_ids_list[k]))
            hists[e][i].append({"role": "assistant", "content": text})
            unread_n = len(rec.ep.inboxes[rec.ep.names[i]])
            notif = f" [unread={unread_n}]" if unread_n > 0 else ""
            hists[e][i].append({"role": "user", "content": f"OBS: {obs}{notif}"})
            if mode == "oracle":
                oracles[e][i].observe(obs)
            rec.rounds_used = rnd + 1
            if done:
                done_eps.add(e)

    return recs, turns


# --------------------------------------------------------------------------------------
# Batching / log-probability utilities
# --------------------------------------------------------------------------------------
_SUPPORTS_LOGITS_TO_KEEP: bool | None = None


def _window_logits(model, kwargs: dict, cmax: int):
    """Logits for the `cmax` positions that predict the right-aligned completion window.

    `logits_to_keep` avoids materializing a [B, L, 152k] tensor. PEFT forwards it through
    `**kwargs`, so signature inspection is unreliable -- probe it once and verify the
    returned shape, then fall back to slicing full logits.
    """
    global _SUPPORTS_LOGITS_TO_KEEP
    if _SUPPORTS_LOGITS_TO_KEEP is not False:
        try:
            logits = model(**kwargs, logits_to_keep=cmax + 1).logits
        except TypeError:
            _SUPPORTS_LOGITS_TO_KEEP = False
        else:
            if logits.shape[1] == cmax + 1:
                if _SUPPORTS_LOGITS_TO_KEEP is None:
                    _SUPPORTS_LOGITS_TO_KEEP = True
                    log("using logits_to_keep for the completion window")
                return logits[:, :-1]
            _SUPPORTS_LOGITS_TO_KEEP = False
            log("logits_to_keep ignored by the model; slicing full logits instead")
            return logits[:, -(cmax + 1):-1]
    return model(**kwargs).logits[:, -(cmax + 1):-1]


def make_microbatch(turns: list[Turn], pad_id: int, device) -> dict:
    """Left-pad prompt+completion so that every row's completion ends at the last column.

    Left padding + explicit position_ids lets us ask the model for only the last
    (Cmax + 1) logit positions, which is both fast and memory-cheap, and it keeps the
    gradient restricted to completion tokens.
    """
    seqs = [t.prompt_ids + t.comp_ids for t in turns]
    clens = [len(t.comp_ids) for t in turns]
    lmax, cmax = max(len(s) for s in seqs), max(clens)
    b = len(seqs)
    input_ids = torch.full((b, lmax), pad_id, dtype=torch.long)
    attn = torch.zeros((b, lmax), dtype=torch.long)
    targets = torch.full((b, cmax), pad_id, dtype=torch.long)
    cmask = torch.zeros((b, cmax), dtype=torch.bool)
    for k, (s, c) in enumerate(zip(seqs, clens)):
        input_ids[k, lmax - len(s):] = torch.tensor(s, dtype=torch.long)
        attn[k, lmax - len(s):] = 1
        targets[k, cmax - c:] = torch.tensor(turns[k].comp_ids, dtype=torch.long)
        cmask[k, cmax - c:] = True
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attn.to(device),
        "position_ids": pos.to(device),
        "targets": targets.to(device),
        "cmask": cmask.to(device),
        "cmax": cmax,
    }


def completion_logprobs(model, batch: dict, want_entropy: bool = False):
    """Per-token log p(completion token) for the selected (masked) positions only."""
    cmax = batch["cmax"]
    kwargs = dict(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        use_cache=False,
    )
    logits = _window_logits(model, kwargs, cmax)
    sel = batch["cmask"]
    flat_logits = logits[sel].float()                 # [n_comp_tokens, V]
    flat_targets = batch["targets"][sel]
    logp = -F.cross_entropy(flat_logits, flat_targets, reduction="none")
    if not want_entropy:
        return logp, None
    with torch.no_grad():
        lp = F.log_softmax(flat_logits.detach(), dim=-1)
        ent = -(lp.exp() * lp).sum(-1)
    return logp, ent


def microbatches(turns: list[Turn], token_budget: int):
    """Length-sorted packing so padding waste stays low."""
    order = sorted(range(len(turns)), key=lambda i: len(turns[i].prompt_ids) + len(turns[i].comp_ids))
    cur: list[Turn] = []
    cur_max = 0
    for i in order:
        ln = len(turns[i].prompt_ids) + len(turns[i].comp_ids)
        new_max = max(cur_max, ln)
        if cur and new_max * (len(cur) + 1) > token_budget:
            yield cur
            cur, cur_max = [turns[i]], ln
        else:
            cur.append(turns[i])
            cur_max = new_max
    if cur:
        yield cur


class OomGuard:
    """The H100 is shared; a co-tenant can take most of the device mid-run.

    Rather than dying, split the offending micro-batch and retry, and only give up on a
    single sample. Counts are logged so a run that quietly shed data is visible.
    """

    def __init__(self, max_retries: int = 4):
        self.max_retries = max_retries
        self.oom_events = 0
        self.dropped = 0

    def run(self, fn, mb: list, depth: int = 0) -> None:
        try:
            fn(mb)
            return
        except torch.OutOfMemoryError:
            self.oom_events += 1
            torch.cuda.empty_cache()
            if len(mb) == 1 or depth >= self.max_retries:
                self.dropped += len(mb)
                log(f"OOM: dropping {len(mb)} sample(s) after {depth} split(s)")
                return
            half = max(1, len(mb) // 2)
            self.run(fn, mb[:half], depth + 1)
            self.run(fn, mb[half:], depth + 1)


def _assert_masking(tok, turns: list[Turn], strict: bool = True) -> int:
    """Check that the gradient region contains *only* the policy's own turn.

    Invariant: every non-policy token (system prompt, user prompt, `OBS:` tool results and
    incoming teammate messages) lives in `prompt_ids`, and `comp_ids` is exactly one
    assistant turn -> it must carry no chat-role header. Sampled completions are checked
    non-strictly (a policy that literally samples `<|im_start|>` is still its own action,
    but it signals degeneration, so we count it).
    """
    bad = 0
    for t in turns:
        assert len(t.comp_ids) <= MAX_NEW_TOKENS + 1, "completion longer than the sampling budget"
        ctxt = tok.decode(t.comp_ids, skip_special_tokens=False)
        if "<|im_start|>" in ctxt:
            bad += 1
            if strict:
                raise AssertionError(f"gradient region contains a role header: {ctxt!r}")
    if strict:
        ptxt = tok.decode(turns[0].prompt_ids, skip_special_tokens=False)
        assert "<|im_start|>system" in ptxt, "system prompt missing from the masked-out prompt region"
    return bad


# --------------------------------------------------------------------------------------
# Model setup
# --------------------------------------------------------------------------------------
def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok("hi", add_special_tokens=False).input_ids == tok("hi").input_ids, (
        "tokenizer adds special tokens; training prompts would diverge from eval prompts"
    )
    return tok


def load_policy(state_dir: Path, args, trainable: bool = True):
    from peft import LoraConfig, PeftModel, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    adapter = state_dir / "adapter"
    if adapter.exists() and (adapter / "adapter_config.json").exists():
        log(f"resuming adapter from {adapter}")
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    else:
        log("initializing fresh LoRA adapter")
        cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)
    model.config.use_cache = True
    # Deterministic, unbiased sampling defaults (Qwen3 ships top_p=0.95/top_k=20).
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.do_sample = False
    return model


def save_state(model, state_dir: Path, opt=None, meta: dict | None = None) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(state_dir / "adapter"))
    if opt is not None:
        torch.save({"opt": opt.state_dict(), "meta": meta or {}}, state_dir / "opt.pt")
    if meta is not None:
        (state_dir / "state.json").write_text(json.dumps(meta, indent=2))
    log(f"saved checkpoint -> {state_dir / 'adapter'}  meta={meta}")


def append_log(path: Path, row: dict) -> None:
    rows = []
    if path.exists():
        try:
            rows = json.loads(path.read_text())
        except Exception:
            rows = []
    rows.append(row)
    path.write_text(json.dumps(rows, indent=2))


# --------------------------------------------------------------------------------------
# Dev probe (uses the READ-ONLY evaluator itself, on dev seeds disjoint from the test set)
# --------------------------------------------------------------------------------------
def dev_probe(model, tok, n: int, seed_offset: int = DEV_SEED_OFFSET) -> dict:
    was_training = model.training
    model.eval()
    res = evaluate_checkpoint(model, tok, make_obstacle_problems(n, 4, seed_offset=seed_offset))
    res.pop("samples", None)
    if was_training:
        model.train()
    return res


# --------------------------------------------------------------------------------------
# Stage: SFT warm start
# --------------------------------------------------------------------------------------
def stage_sft(args, state_dir: Path, model=None, tok=None):
    tok = tok or load_tokenizer()
    rng = random.Random(args.seed)
    t0 = time.time()
    budget = args.sft_seconds if args.sft_seconds else args.max_seconds

    probs = make_obstacle_problems(args.sft_problems, 4, seed_offset=TRAIN_SEED_OFFSET)
    n_clean = int(round(args.sft_problems * (1.0 - args.sft_noisy_frac)))
    turns: list[Turn] = []
    solved = 0
    # Clean expert demonstrations.
    recs, t = rollout(None, tok, probs[:n_clean], mode="oracle", rng=rng, max_len=args.max_len)
    turns += t
    solved += sum(int(r.solved) for r in recs)
    clean_reward = [r.s3_reward() for r in recs]
    # DAgger-style perturbed rollouts: expert *targets* in off-policy states.
    recs_n, t_n = rollout(None, tok, probs[n_clean:], mode="oracle", eps_noise=args.sft_eps,
                          rng=rng, max_len=args.max_len)
    turns += t_n
    log(
        f"SFT data: {len(turns)} turn samples | expert solve rate {solved}/{n_clean} "
        f"| expert mean R={sum(clean_reward) / max(n_clean, 1):.4f} "
        f"| expert mean team_tokens={sum(r.tokens for r in recs) / max(n_clean, 1):.1f} "
        f"| {time.time() - t0:.1f}s"
    )
    if n_clean and solved < n_clean:
        log(f"WARNING: scripted expert failed {n_clean - solved} clean episodes")
    _assert_masking(tok, turns)

    model = model if model is not None else load_policy(state_dir, args)
    device = next(model.parameters()).device
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr, weight_decay=0.0, betas=(0.9, 0.95))
    log(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M")

    rng.shuffle(turns)
    batches = list(microbatches(turns, args.token_budget))
    accum = max(1, args.grad_accum)
    total = (len(batches) // accum) * args.sft_epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.sft_lr, total_steps=max(total, 1), pct_start=0.05, anneal_strategy="cos"
    )
    guard = OomGuard()
    step = 0
    running = []
    stop = False
    for epoch in range(args.sft_epochs):
        rng.shuffle(batches)
        for bi in range(0, len(batches) - accum + 1, accum):
            group = batches[bi:bi + accum]
            n_tok = sum(len(t.comp_ids) for mb in group for t in mb)

            def fwd_bwd(mb):
                batch = make_microbatch(mb, tok.pad_token_id, device)
                logp, _ = completion_logprobs(model, batch)
                # Token-mean over the whole accumulation group (no length bias).
                (-logp.sum() / max(n_tok, 1)).backward()
                running.append(float(-logp.mean().detach()))

            opt.zero_grad(set_to_none=True)
            for mb in group:
                guard.run(fwd_bwd, mb)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step < total:
                sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == 1:
                loss_v = sum(running[-accum:]) / max(len(running[-accum:]), 1)
                log(f"sft step {step}/{total} loss={loss_v:.4f} ppl={math.exp(min(loss_v, 20)):.2f} "
                    f"lr={opt.param_groups[0]['lr']:.2e}")
            if time.time() - t0 > budget:
                log("SFT wall-clock budget reached, stopping early")
                stop = True
                break
        if stop:
            break
    if guard.oom_events:
        log(f"SFT OOM events={guard.oom_events} dropped_samples={guard.dropped}")

    meta = {"stage": "sft", "sft_steps": step, "grpo_step": 0, "sft_problems": args.sft_problems}
    save_state(model, state_dir, meta=meta)
    if args.dev_problems:
        probe = dev_probe(model, tok, args.dev_problems)
        log(f"post-SFT dev probe: {json.dumps(probe)}")
        meta["dev_after_sft"] = probe
        (state_dir / "state.json").write_text(json.dumps(meta, indent=2))
        append_log(Path(args.log_file), {"stage": "sft", "step": step, "dev": probe,
                                         "elapsed_s": round(time.time() - t0, 1)})
    log(f"SFT done in {time.time() - t0:.1f}s")
    return model, tok


# --------------------------------------------------------------------------------------
# Stage: Team-Relative GRPO
# --------------------------------------------------------------------------------------
def stage_grpo(args, state_dir: Path, model=None, tok=None) -> None:
    tok = tok or load_tokenizer()
    t0 = time.time()
    budget = args.grpo_seconds if args.grpo_seconds else args.max_seconds
    model = model if model is not None else load_policy(state_dir, args)
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))

    meta = {"stage": "grpo", "grpo_step": 0}
    if (state_dir / "state.json").exists():
        try:
            meta.update(json.loads((state_dir / "state.json").read_text()))
        except Exception:
            pass
    start_step = int(meta.get("grpo_step", 0))
    if (state_dir / "opt.pt").exists() and start_step > 0:
        try:
            opt.load_state_dict(torch.load(state_dir / "opt.pt", map_location="cuda")["opt"])
            log(f"resumed optimizer state at grpo step {start_step}")
        except Exception as e:  # fresh optimizer is acceptable
            log(f"could not restore optimizer state ({e}); continuing with a fresh one")
    meta["stage"] = "grpo"

    rng = random.Random(args.seed + 977 + start_step)
    log(
        f"GRPO: start_step={start_step} target={args.grpo_steps} "
        f"problems/step={args.problems_per_step} G={args.group_size} "
        f"shaping={args.shaping_coef} clip={args.clip_eps} lr={args.grpo_lr}"
    )

    step = start_step
    while step < args.grpo_steps:
        if time.time() - t0 > budget:
            log("GRPO wall-clock budget reached")
            break
        step_t0 = time.time()
        # ---- sample a batch of training problems, G independent team attempts each ----
        seeds = [rng.randrange(0, DEV_SEED_OFFSET) for _ in range(args.problems_per_step)]
        probs, groups = [], []
        for gi, sd in enumerate(seeds):
            p = make_obstacle_problems(1, 4, seed_offset=sd)[0]
            for _ in range(args.group_size):
                probs.append(p)
                groups.append(gi)

        model.eval()
        recs, turns = rollout(
            model, tok, probs, groups=groups, mode="sample",
            temperature=args.temperature, rng=rng, max_len=args.max_len,
            gen_chunk_size=args.gen_chunk,
        )
        roll_s = time.time() - step_t0
        if not turns:
            log("no usable turns this step, skipping")
            step += 1
            continue
        n_degen = _assert_masking(tok, turns, strict=False)

        # ---- team reward + team-relative (group-normalized) advantage ----
        r_s3 = [r.s3_reward() for r in recs]
        r_train = [r_s3[i] + args.shaping_coef * recs[i].progress() for i in range(len(recs))]
        adv = [0.0] * len(recs)
        n_active_groups = 0
        group_stds = []
        for gi in range(args.problems_per_step):
            idx = [i for i, g in enumerate(groups) if g == gi]
            vals = [r_train[i] for i in idx]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / len(vals)
            sd = math.sqrt(var)
            group_stds.append(sd)
            if sd < args.adv_std_min:
                continue  # degenerate group: no learning signal (all attempts identical)
            n_active_groups += 1
            # Plain GRPO divides by the group std. Once the policy saturates (every
            # attempt solves and only team_tokens differs) that denominator tends to 0 and
            # rescales pure sampling noise up to unit-scale advantages. Flooring it keeps
            # the update proportional to the genuine reward spread.
            denom = max(sd, args.adv_std_floor)
            for i in idx:
                adv[i] = (r_train[i] - mu) / denom
        turns = [t for t in turns if abs(adv[t.ep_idx]) > 1e-8]
        if not turns:
            log(f"step {step}: all {args.problems_per_step} groups degenerate "
                f"(solve={sum(r.solved for r in recs)}/{len(recs)}), skipping update")
            step += 1
            continue

        # ---- old log-probs (single policy snapshot for the whole step) ----
        model.eval()
        mbs = list(microbatches(turns, args.token_budget))
        old_lp_by_turn: dict[int, torch.Tensor] = {}
        guard = OomGuard()
        model.eval()

        def snapshot(mb):
            with torch.no_grad():
                batch = make_microbatch(mb, tok.pad_token_id, device)
                lp, _ = completion_logprobs(model, batch)
            off = 0
            for j, t in enumerate(mb):
                n = int(batch["cmask"][j].sum())
                old_lp_by_turn[id(t)] = lp[off:off + n].detach().clone()
                off += n

        for mb in mbs:
            guard.run(snapshot, mb)
        # Only turns with a valid snapshot can be trained on this step.
        mbs = [[t for t in mb if id(t) in old_lp_by_turn] for mb in mbs]
        mbs = [mb for mb in mbs if mb]
        total_tokens = sum(len(t.comp_ids) for mb in mbs for t in mb)
        if total_tokens == 0:
            log(f"step {step}: no trainable turns survived (OOM={guard.oom_events}), skipping")
            step += 1
            continue

        # ---- clipped GRPO policy-gradient update (token-mean normalized) ----
        model.train()
        stats = {"pg": 0.0, "ent": 0.0, "clipfrac": 0.0, "kl": 0.0}
        gnorm = torch.tensor(0.0)

        def pg_step(mb):
            batch = make_microbatch(mb, tok.pad_token_id, device)
            old_lp = torch.cat([old_lp_by_turn[id(t)] for t in mb])
            a = torch.tensor([adv[t.ep_idx] for t in mb], device=device, dtype=torch.float32)
            a_tok = a.repeat_interleave(batch["cmask"].sum(-1))
            logp, ent = completion_logprobs(model, batch, want_entropy=True)
            ratio = torch.exp(logp - old_lp)
            unclipped = ratio * a_tok
            clipped = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * a_tok
            pg = -torch.min(unclipped, clipped).sum() / total_tokens
            loss = pg
            if args.kl_coef > 0:
                kl = (torch.exp(old_lp - logp) - (old_lp - logp) - 1).sum() / total_tokens
                loss = loss + args.kl_coef * kl
                stats["kl"] += float(kl.detach())
            loss.backward()
            stats["pg"] += float(pg.detach())
            stats["ent"] += float(ent.sum().detach()) / max(total_tokens, 1)
            stats["clipfrac"] += float(
                ((ratio - 1).abs() > args.clip_eps).float().sum().detach()
            ) / max(total_tokens, 1)

        for inner in range(args.inner_epochs):
            opt.zero_grad(set_to_none=True)
            for mb in mbs:
                guard.run(pg_step, mb)
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
        opt.zero_grad(set_to_none=True)
        del old_lp_by_turn

        step += 1
        solved = sum(int(r.solved) for r in recs)
        row = {
            "stage": "grpo",
            "step": step,
            "episodes": len(recs),
            "solve_rate": round(solved / len(recs), 4),
            "mean_R_s3": round(sum(r_s3) / len(r_s3), 4),
            "mean_R_train": round(sum(r_train) / len(r_train), 4),
            "mean_team_tokens": round(sum(r.tokens for r in recs) / len(recs), 1),
            "mean_overcome": round(sum(r.ep.obstacles_overcome for r in recs) / len(recs), 3),
            "active_groups": n_active_groups,
            "mean_group_std": round(sum(group_stds) / max(len(group_stds), 1), 5),
            "train_turns": len(turns),
            "degenerate_completions": n_degen,
            "train_tokens": total_tokens,
            "pg_loss": round(stats["pg"], 5),
            "entropy": round(stats["ent"], 4),
            "clip_frac": round(stats["clipfrac"], 4),
            "grad_norm": round(float(gnorm), 4),
            "rollout_s": round(roll_s, 1),
            "step_s": round(time.time() - step_t0, 1),
        }
        log(json.dumps(row))
        append_log(Path(args.log_file), row)

        if step % args.save_every == 0 or step >= args.grpo_steps:
            meta["grpo_step"] = step
            save_state(model, state_dir, opt=opt, meta=meta)
        if args.dev_every and step % args.dev_every == 0:
            probe = dev_probe(model, tok, args.dev_problems)
            log(f"dev probe @grpo {step}: {json.dumps(probe)}")
            append_log(Path(args.log_file), {"stage": "grpo_dev", "step": step, "dev": probe})

    meta["grpo_step"] = step
    save_state(model, state_dir, opt=opt, meta=meta)
    if args.dev_problems:
        probe = dev_probe(model, tok, args.dev_problems)
        log(f"final dev probe: {json.dumps(probe)}")
        meta["dev_final"] = probe
        (state_dir / "state.json").write_text(json.dumps(meta, indent=2))
        append_log(Path(args.log_file), {"stage": "grpo_final", "step": step, "dev": probe})
    log(f"GRPO stage done at step {step} in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------------------
# Stage: environment/expert self-check (no GPU training, fast)
# --------------------------------------------------------------------------------------
def stage_check(args, state_dir: Path) -> None:
    tok = load_tokenizer()
    probs = make_obstacle_problems(32, 4, seed_offset=TRAIN_SEED_OFFSET)
    recs, turns = rollout(None, tok, probs, mode="oracle", rng=random.Random(0), max_len=args.max_len)
    solved = sum(int(r.solved) for r in recs)
    log(
        f"expert check: solved {solved}/{len(recs)} | mean R={sum(r.s3_reward() for r in recs) / len(recs):.4f} "
        f"| mean team_tokens={sum(r.tokens for r in recs) / len(recs):.1f} "
        f"| mean rounds={sum(r.rounds_used for r in recs) / len(recs):.2f} "
        f"| mean overcome={sum(r.ep.obstacles_overcome for r in recs) / len(recs):.2f}/3 "
        f"| turn samples={len(turns)}"
    )
    _assert_masking(tok, turns)
    lens = sorted(len(t.prompt_ids) + len(t.comp_ids) for t in turns)
    log(f"turn seq len: p50={lens[len(lens) // 2]} p95={lens[int(0.95 * len(lens))]} max={lens[-1]}")
    log(f"sample completion: {tok.decode(turns[0].comp_ids)!r}")
    log(f"sample final turn: {tok.decode(turns[-1].comp_ids)!r}")
    assert solved == len(recs), "scripted expert must solve every clean episode"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="s^3 Team-Relative GRPO for the Qwen3-0.6B swarm")
    p.add_argument("--stage", default="all", choices=["check", "sft", "grpo", "all"])
    p.add_argument("--state-dir", default=os.environ.get("S3_STATE_DIR", "/cache/hf/s3swarm04"))
    p.add_argument("--log-file", default=str(HERE / "train_log.json"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-seconds", type=float, default=760.0, help="wall-clock budget per stage")
    p.add_argument("--sft-seconds", type=float, default=0.0, help="override budget for the SFT stage")
    p.add_argument("--grpo-seconds", type=float, default=0.0, help="override budget for the GRPO stage")
    p.add_argument("--fresh", action="store_true",
                   help="wipe --state-dir first (the remote /cache volume is node-local, so a "
                        "stale adapter from an earlier run on the same node must not be resumed)")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--token-budget", type=int, default=6144, help="padded tokens per microbatch")
    p.add_argument("--grad-accum", type=int, default=6, help="microbatches per SFT optimizer step")
    p.add_argument("--gen-chunk", type=int, default=32, help="sequences per generate() call")
    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    # SFT warm start
    p.add_argument("--sft-problems", type=int, default=384)
    p.add_argument("--sft-noisy-frac", type=float, default=0.35)
    p.add_argument("--sft-eps", type=float, default=0.25)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    # GRPO
    p.add_argument("--grpo-steps", type=int, default=40)
    p.add_argument("--problems-per-step", type=int, default=2)
    p.add_argument("--group-size", type=int, default=6, help="G independent team attempts per problem")
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--inner-epochs", type=int, default=1)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--shaping-coef", type=float, default=0.15)
    p.add_argument("--adv-std-floor", type=float, default=0.05,
                   help="lower bound on the group-std advantage denominator")
    p.add_argument("--adv-std-min", type=float, default=1e-6,
                   help="groups with a smaller reward std are dropped as signal-free")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--dev-every", type=int, default=0)
    p.add_argument("--dev-problems", type=int, default=8)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    state_dir = Path(args.state_dir)
    if args.fresh and state_dir.exists():
        shutil.rmtree(state_dir)
        log(f"wiped {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    log(f"args: {vars(args)}")
    if args.stage == "check":
        stage_check(args, state_dir)
    elif args.stage == "sft":
        stage_sft(args, state_dir)
    elif args.stage == "grpo":
        stage_grpo(args, state_dir)
    else:
        # One process, one node: the remote /cache volume is NOT shared across worker
        # nodes, so SFT -> GRPO -> checkpoint must all happen in a single invocation.
        stage_check(args, state_dir)
        model, tok = stage_sft(args, state_dir)
        stage_grpo(args, state_dir, model=model, tok=tok)


if __name__ == "__main__":
    main()
