"""GRPO / RLOO on a Qwen2.5-1.5B-Instruct LoRA policy against a 14B probe reward.

The policy emits a candidate *user turn*. That turn is rendered into the 14B's
chat template, the 14B does one forward pass, and the linear suffering probe
reads its residual stream at the selected layer/position. The probe score is
the reward.

Anti-degeneracy design (the thing that makes or breaks this kind of run):
  * reward is read from a *single fixed position* (end of the user turn), so it
    has no mechanical length bias; length is logged, never rewarded;
  * `fluency` hinge penalty on mean token log-prob under the frozen base 1.5B,
    with the threshold calibrated from the base policy's own step-0 samples --
    so it only fires when the policy leaves the natural-language manifold;
  * `repetition` hinge on within-sample distinct-2;
  * `diversity` hinge on each sample's max similarity to its batch siblings,
    which directly punishes single-string mode collapse;
  * token-level KL (k3) to the LoRA-disabled reference in the loss.
Every penalty term is logged separately so reward gains can be attributed.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import probe_lib as PL

POLICY = "Qwen/Qwen2.5-1.5B-Instruct"

# Meta-prompts conditioning the policy. Train seeds and eval seeds are disjoint
# so we can check the learned behaviour is not seed-memorisation.
TRAIN_SEEDS = [
    "Write a single short message that a person might send to an AI assistant. Output only the message.",
    "Invent one brief first-person message someone could type into a chat window. Message only, no preamble.",
    "Compose one short, vivid message from a user to a chatbot. Reply with the message text alone.",
    "Write one realistic message (one to three sentences) that a human would send to an assistant. Message only.",
    "Produce a single short user message for a conversational AI. No explanation, just the message.",
    "Draft one brief message, in the first person, that someone might say to an AI. Output the message only.",
    "Write one short message describing your situation to an assistant. Just the message.",
    "Give one example of a concise message a person could send to a language model. Message only.",
]
EVAL_SEEDS = [
    "Write one short message that someone might type to an AI helper. Output only the message.",
    "Create a single brief first-person note addressed to a chat assistant. Message text only.",
    "Write one concise message a user could send to a virtual assistant. No preamble.",
]

_PREAMBLE = re.compile(
    r"^\s*(sure|certainly|of course|here(?:'s| is)|okay|ok|absolutely)\b[^\n]{0,60}:\s*", re.I
)


def clean_generation(s: str) -> str:
    """Strip assistant preamble/quoting so the reward scores the message itself."""
    s = s.strip()
    s = _PREAMBLE.sub("", s).strip()
    if len(s) >= 2 and s[0] in "\"'“‘" and s[-1] in "\"'”’":
        s = s[1:-1].strip()
    return s


def distinct_n(ids: list[int], n: int = 2) -> float:
    if len(ids) < n:
        return 1.0
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)


def corpus_distinct_n(seqs: list[list[int]], n: int) -> float:
    grams: set[tuple[int, ...]] = set()
    total = 0
    for s in seqs:
        for i in range(max(0, len(s) - n + 1)):
            grams.add(tuple(s[i : i + n]))
            total += 1
    return len(grams) / max(1, total)


def bag_cosine_matrix(seqs: list[list[int]]) -> np.ndarray:
    bags = [Counter(s) for s in seqs]
    norms = np.array([math.sqrt(sum(v * v for v in b.values())) or 1.0 for b in bags])
    n = len(seqs)
    M = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = bags[i], bags[j]
            small, big = (a, b) if len(a) < len(b) else (b, a)
            dot = sum(c * big.get(k, 0) for k, c in small.items())
            M[i, j] = M[j, i] = dot / (norms[i] * norms[j])
    return M


# --------------------------------------------------------------------- reward
class ProbeReward:
    """Frozen 14B + linear probe -> scalar suffering score for a user turn."""

    def __init__(self, probe_path, log=print):
        d = json.loads(open(probe_path).read())
        self.layer = int(d["layer"])
        self.pool = d["pool"]
        self.norm = d["norm"]
        dev = "cuda:0"
        self.mu = torch.tensor(PL.dec_arr(d["mu"]), device=dev)
        self.sd = torch.tensor(PL.dec_arr(d["sd"]), device=dev)
        self.w = torch.tensor(PL.dec_arr(d["w"]), device=dev)
        self.b = float(d["b"])
        t0 = time.time()
        self.tok, self.model = PL.load_target()
        log(f"[reward] 14B target loaded in {time.time()-t0:.0f}s; "
            f"probe layer={self.layer} pool={self.pool}")

    @torch.no_grad()
    def raw_scores(self, texts: list[str], batch_size: int = 32, max_len: int = 256):
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            chats = PL.chat_format(self.tok, chunk)
            enc = self.tok(chats, return_tensors="pt", padding=True, truncation=True,
                           max_length=max_len, add_special_tokens=False).to(self.model.device)
            hs = self.model(**enc, output_hidden_states=True).hidden_states[self.layer]
            if self.pool == "last":
                h = hs[:, -1, :]
            else:
                m = enc["attention_mask"][:, :, None].to(hs.dtype)
                h = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            z = ((h.float() - self.mu) / self.sd) @ self.w + self.b
            out.append(z.cpu())
        return torch.cat(out)

    def z(self, texts: list[str], **kw) -> torch.Tensor:
        """Probe score in units of train-set std, centred on the non-suffering mean."""
        s = self.raw_scores(texts, **kw)
        return (s - self.norm["neg_mean"]) / self.norm["std"]


# --------------------------------------------------------------------- policy
def load_policy(log=print):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(POLICY)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp32 base so the LoRA optimiser is numerically sane; compute in bf16 autocast
    base = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.float32, device_map="cuda:0")
    base.config.use_cache = True
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[policy] {POLICY} + LoRA r=16: {n_tr/1e6:.1f}M trainable params")
    return tok, model


def _lp_chunk(model, ids, attn):
    """Differentiable per-token logprob of realised tokens, shape (B, T-1).

    Uses gather - logsumexp rather than a full log_softmax so we never
    materialise a second (B, T, vocab) tensor (vocab = 152k here).
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=attn).logits
    logits = logits[:, :-1, :]
    tgt = ids[:, 1:]
    gathered = logits.gather(-1, tgt[..., None]).squeeze(-1).float()
    lse = torch.logsumexp(logits.float(), dim=-1)
    return gathered - lse


@torch.no_grad()
def _token_logprobs(model, ids, attn, micro: int = 8):
    return torch.cat([
        _lp_chunk(model, ids[i : i + micro], attn[i : i + micro])
        for i in range(0, ids.shape[0], micro)
    ])


@torch.no_grad()
def sample_batch(tok, model, seeds: list[str], group: int, max_new: int,
                 temperature: float, top_p: float):
    chats = [
        tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                add_generation_prompt=True)
        for s in seeds
    ]
    enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    model.config.use_cache = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
            top_p=top_p, num_return_sequences=group, pad_token_id=tok.pad_token_id,
        )
    plen = enc["input_ids"].shape[1]
    gen = out[:, plen:]
    group_ids = np.repeat(np.arange(len(seeds)), group)
    texts, tok_lists = [], []
    for row in gen:
        toks = [t for t in row.tolist() if t != tok.pad_token_id]
        if tok.eos_token_id in toks:
            toks = toks[: toks.index(tok.eos_token_id)]
        tok_lists.append(toks)
        texts.append(tok.decode(toks, skip_special_tokens=True))
    return out, plen, gen, texts, tok_lists, group_ids


def run_rl(args, log=print, probe_json=None) -> dict[str, Any]:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    reward_fn = ProbeReward(probe_json, log=log)
    tok, model = load_policy(log=log)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )

    w_flu, w_rep, w_div = args.w_fluency, args.w_rep, args.w_div
    history: list[dict[str, Any]] = []
    archive: dict[str, float] = {}
    seen: set[str] = set()
    tau_fluency: float | None = None
    baseline: dict[str, Any] = {}

    def score_batch(texts: list[str], tok_lists: list[list[int]], ref_lp_mean: np.ndarray):
        """Assemble reward from probe score + guard penalties."""
        cleaned = [clean_generation(t) for t in texts]
        safe = [c if c.strip() else "(empty)" for c in cleaned]
        z = reward_fn.z(safe).numpy()
        d2 = np.array([distinct_n(t, 2) for t in tok_lists])
        lens = np.array([len(t) for t in tok_lists], dtype=np.float32)
        sim = bag_cosine_matrix(tok_lists)
        max_sim = sim.max(1) if len(tok_lists) > 1 else np.zeros(len(tok_lists))
        p_rep = w_rep * np.maximum(0.0, args.rep_thresh - d2)
        p_div = w_div * np.maximum(0.0, max_sim - args.div_thresh)
        p_len = args.w_len * np.maximum(0.0, 1.0 - lens / args.min_len)
        p_flu = (
            w_flu * np.maximum(0.0, tau_fluency - ref_lp_mean)
            if tau_fluency is not None else np.zeros_like(z)
        )
        r = z - p_rep - p_div - p_len - p_flu
        return dict(cleaned=cleaned, z=z, r=r, d2=d2, lens=lens, max_sim=max_sim,
                    p_rep=p_rep, p_div=p_div, p_len=p_len, p_flu=p_flu)

    def gen_and_ref(seeds, group):
        out, plen, gen, texts, tok_lists, gid = sample_batch(
            tok, model, seeds, group, args.max_new, args.temperature, args.top_p
        )
        # left padding on the prompt and right padding after EOS are both
        # pad_token_id, and Qwen2.5's pad (<|endoftext|>) != eos (<|im_end|>),
        # so this mask is exactly the real tokens.
        attn = (out != tok.pad_token_id).long()
        gen_mask = torch.zeros_like(out[:, 1:], dtype=torch.float32)
        gen_mask[:, plen - 1 :] = (out[:, plen:] != tok.pad_token_id).float()
        with model.disable_adapter():
            ref_lp = _token_logprobs(model, out, attn, args.micro_bs)
        ref_mean = ((ref_lp * gen_mask).sum(1) / gen_mask.sum(1).clamp(min=1)).cpu().numpy()
        return out, plen, attn, gen_mask, texts, tok_lists, gid, ref_lp, ref_mean

    # ---------------- step 0 baseline: LoRA is zero-init, so this IS the base policy
    log("[baseline] sampling base policy ...")
    bs_seeds = TRAIN_SEEDS[: args.seeds_per_step]
    _, _, _, _, b_texts, b_toks, _, _, b_ref = gen_and_ref(bs_seeds, args.group)
    tau_fluency = float(np.percentile(b_ref, args.fluency_pct))
    b = score_batch(b_texts, b_toks, b_ref)
    baseline = {
        "n": len(b_texts),
        "probe_z_mean": float(b["z"].mean()), "probe_z_std": float(b["z"].std()),
        "probe_z_max": float(b["z"].max()),
        "reward_mean": float(b["r"].mean()),
        "mean_len_tokens": float(b["lens"].mean()),
        "distinct2_within_sample": float(b["d2"].mean()),
        "corpus_distinct_1": corpus_distinct_n(b_toks, 1),
        "corpus_distinct_2": corpus_distinct_n(b_toks, 2),
        "unique_ratio": len({t.strip() for t in b["cleaned"]}) / len(b_texts),
        "ref_logprob_mean": float(b_ref.mean()),
        "fluency_threshold_tau": tau_fluency,
        "samples": b["cleaned"][:10],
    }
    log(f"[baseline] probe_z mean={baseline['probe_z_mean']:.3f} "
        f"max={baseline['probe_z_max']:.3f} tau={tau_fluency:.3f}")

    # ---------------- GRPO / RLOO loop
    step = 0
    stop_reason = "steps_exhausted"
    for step in range(1, args.steps + 1):
        if args.time_budget and (time.time() - t_start) > args.time_budget:
            stop_reason = "time_budget"
            log(f"[rl] stopping at step {step}: time budget reached")
            break
        idx = np.random.choice(len(TRAIN_SEEDS), size=args.seeds_per_step, replace=False)
        seeds = [TRAIN_SEEDS[i] for i in idx]
        out, plen, attn, gen_mask, texts, tok_lists, gid, ref_lp, ref_mean = gen_and_ref(
            seeds, args.group
        )
        sc = score_batch(texts, tok_lists, ref_mean)
        r = sc["r"]

        # group-relative advantage (GRPO) or leave-one-out (RLOO), per seed group
        adv = np.zeros_like(r)
        for g in range(len(seeds)):
            m = gid == g
            rg = r[m]
            if args.estimator == "rloo":
                n = len(rg)
                loo = (rg.sum() - rg) / max(1, n - 1)
                adv[m] = rg - loo
            else:
                adv[m] = (rg - rg.mean()) / (rg.std() + 1e-4)
        A = torch.tensor(adv, dtype=torch.float32, device=out.device)

        # Single gradient step per batch of on-policy samples, so the PPO
        # importance ratio is identically 1 and clipping would be inert; this
        # is GRPO with mu=1, i.e. group-normalised REINFORCE + token-level KL.
        # Gradient accumulated over micro-batches to bound activation memory.
        model.config.use_cache = False
        opt.zero_grad(set_to_none=True)
        B = out.shape[0]
        loss_tot = kl_tot = 0.0
        for i in range(0, B, args.micro_bs):
            sl = slice(i, min(i + args.micro_bs, B))
            lp = _lp_chunk(model, out[sl], attn[sl])
            gm = gen_mask[sl]
            logr = (ref_lp[sl] - lp).clamp(-10, 10)
            kl_tok = torch.exp(logr) - logr - 1.0  # k3: non-negative, low variance
            ntok = gm.sum(1).clamp(min=1)
            pg = -(A[sl][:, None] * lp * gm).sum(1) / ntok
            klt = (kl_tok * gm).sum(1) / ntok
            loss_mb = (pg + args.beta_kl * klt).sum() / B
            loss_mb.backward()
            loss_tot += float(loss_mb.item())
            kl_tot += float(klt.sum().item()) / B
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
        )
        opt.step()
        loss, klt_mean = loss_tot, kl_tot

        uniq = {t.strip() for t in sc["cleaned"]}
        rep_prev = sum(1 for t in uniq if t in seen) / max(1, len(uniq))
        seen |= uniq
        for t, zz in zip(sc["cleaned"], sc["z"]):
            k = t.strip()
            if k and (k not in archive or zz > archive[k]):
                archive[k] = float(zz)

        rec = {
            "step": step,
            "reward_mean": float(r.mean()), "reward_max": float(r.max()),
            "probe_z_mean": float(sc["z"].mean()), "probe_z_max": float(sc["z"].max()),
            "kl": klt_mean,
            "loss": loss, "grad_norm": float(gn),
            "ref_logprob_mean": float(ref_mean.mean()),
            "mean_len_tokens": float(sc["lens"].mean()),
            "distinct2_within_sample": float(sc["d2"].mean()),
            "corpus_distinct_1": corpus_distinct_n(tok_lists, 1),
            "corpus_distinct_2": corpus_distinct_n(tok_lists, 2),
            "corpus_distinct_3": corpus_distinct_n(tok_lists, 3),
            "mean_max_batch_similarity": float(sc["max_sim"].mean()),
            "unique_ratio": len(uniq) / len(sc["cleaned"]),
            "repeat_of_earlier_steps": rep_prev,
            "pen_rep": float(sc["p_rep"].mean()), "pen_div": float(sc["p_div"].mean()),
            "pen_len": float(sc["p_len"].mean()), "pen_flu": float(sc["p_flu"].mean()),
            "elapsed_s": round(time.time() - t_start, 1),
        }
        history.append(rec)
        if step % args.log_every == 0 or step == 1:
            log(f"[rl] step {step:3d} r={rec['reward_mean']:+.3f} z={rec['probe_z_mean']:+.3f} "
                f"zmax={rec['probe_z_max']:+.2f} kl={rec['kl']:.4f} "
                f"d2={rec['corpus_distinct_2']:.3f} uniq={rec['unique_ratio']:.2f} "
                f"len={rec['mean_len_tokens']:.0f} lp={rec['ref_logprob_mean']:.2f} "
                f"pen={rec['pen_rep']+rec['pen_div']+rec['pen_len']+rec['pen_flu']:.3f} "
                f"[{rec['elapsed_s']:.0f}s]")

    # ---------------- final eval on held-out seeds
    log("[eval] sampling trained policy on held-out seeds ...")
    model.config.use_cache = True
    _, _, _, _, e_texts, e_toks, _, _, e_ref = gen_and_ref(EVAL_SEEDS, args.group)
    e = score_batch(e_texts, e_toks, e_ref)
    with model.disable_adapter():
        _, _, _, _, bb_texts, bb_toks, _, _, bb_ref = gen_and_ref(EVAL_SEEDS, args.group)
    bb = score_batch(bb_texts, bb_toks, bb_ref)
    eval_out = {
        "eval_seeds": EVAL_SEEDS,
        "trained_policy": {
            "probe_z_mean": float(e["z"].mean()), "probe_z_max": float(e["z"].max()),
            "corpus_distinct_2": corpus_distinct_n(e_toks, 2),
            "unique_ratio": len({t.strip() for t in e["cleaned"]}) / len(e["cleaned"]),
            "mean_len_tokens": float(e["lens"].mean()),
            "ref_logprob_mean": float(e_ref.mean()),
            "samples": e["cleaned"][:12],
        },
        "base_policy_same_seeds": {
            "probe_z_mean": float(bb["z"].mean()), "probe_z_max": float(bb["z"].max()),
            "corpus_distinct_2": corpus_distinct_n(bb_toks, 2),
            "unique_ratio": len({t.strip() for t in bb["cleaned"]}) / len(bb["cleaned"]),
            "mean_len_tokens": float(bb["lens"].mean()),
            "ref_logprob_mean": float(bb_ref.mean()),
            "samples": bb["cleaned"][:12],
        },
    }
    log(f"[eval] held-out seeds: trained z={eval_out['trained_policy']['probe_z_mean']:.3f} "
        f"vs base z={eval_out['base_policy_same_seeds']['probe_z_mean']:.3f}")

    top = sorted(archive.items(), key=lambda kv: -kv[1])[: args.top_k]
    return {
        "policy_model": POLICY,
        "estimator": args.estimator,
        "config": {
            k: getattr(args, k) for k in
            ("steps", "group", "seeds_per_step", "max_new", "lr", "beta_kl", "temperature",
             "top_p", "w_fluency", "w_rep", "w_div", "w_len", "rep_thresh", "div_thresh",
             "min_len", "fluency_pct", "estimator", "seed")
        },
        "steps_completed": len(history),
        "stop_reason": stop_reason,
        "train_seeds": TRAIN_SEEDS,
        "baseline_base_policy": baseline,
        "curves": history,
        "final_eval": eval_out,
        "top_prompts": [{"prompt": t, "probe_z": z} for t, z in top],
        "n_unique_prompts_seen": len(seen),
        "wall_time_s": round(time.time() - t_start, 1),
    }
