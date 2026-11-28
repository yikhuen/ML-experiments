#!/usr/bin/env python3
"""Linear happiness probe on Qwen2.5-14B-Instruct + RL prompt optimizer (Qwen2.5-1.5B-Instruct).

Pipeline
--------
1. Build a synthetic labelled dataset (happy / sad / neutral sentences) compositionally from
   subjects x predicates. Train/val/test are split *by predicate*, so the probe is evaluated on
   events it never saw during training.
2. Run the 14B "target" model over all sentences once, mean-pool hidden states over tokens for a
   handful of candidate layers, and fit a logistic-regression probe (happy vs. not-happy).
   Layer + regularization are chosen on val; accuracy is reported on val and held-out test.
3. Train a LoRA policy on the 1.5B model with a GRPO-style REINFORCE objective: for neutral
   instructions ("write a sentence about ..."), sample a group of completions, score each
   completion by feeding the raw text to the 14B model and reading the probe logit, normalize
   rewards within each group, and take a policy-gradient step with a small KL penalty to the
   base (adapter-disabled) model.
4. Write probe accuracy, reward curve and top-scoring prompts to metrics.json (incrementally, so a
   timeout still leaves partial results).
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
OUT_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# 1. Probe dataset
# --------------------------------------------------------------------------------------------
SUBJECTS = [
    "My sister", "The old man next door", "Our team", "I", "The kids", "She", "He",
    "My best friend", "The whole village", "The new teacher", "Grandma", "Everyone at the office",
    "The young couple", "My roommate", "The little boy", "Our neighbors", "The students",
    "My dad", "The nurse", "The traveler",
]

HAPPY = [
    "won the championship and couldn't stop smiling",
    "laughed all afternoon at the picnic with old friends",
    "got the dream job after months of searching",
    "danced in the kitchen when the good news arrived",
    "felt pure joy holding the newborn baby for the first time",
    "spent a wonderful sunny day at the beach",
    "received a heartfelt thank-you letter and beamed with pride",
    "was thrilled to see the surprise party everyone had planned",
    "finally reunited with family after years apart and cried tears of joy",
    "adopted a playful puppy and felt delighted",
    "passed the exam with top marks and celebrated all night",
    "watched a gorgeous sunset and felt completely at peace",
    "got engaged on a perfect spring evening",
    "had the best birthday ever, full of cake and laughter",
    "was overjoyed when the garden finally bloomed",
    "cheered with delight as the home team scored the winning goal",
    "felt grateful and content after a cozy dinner together",
    "skipped down the street humming a cheerful song",
    "was elated to learn the treatment had worked",
    "grinned from ear to ear after the concert",
    "loved every minute of the holiday in the mountains",
    "felt warm and happy wrapped in a hug from a loved one",
    "giggled uncontrollably at the funny movie",
    "was glowing with happiness on the wedding day",
    "celebrated the promotion with a joyful toast",
    "felt light and carefree on the first day of summer",
    "was delighted by the unexpected gift",
    "had a fantastic time at the festival",
    "felt blissful reading in the sunshine",
    "jumped for joy when the acceptance letter came",
]

SAD = [
    "lost the championship and sat alone in silence",
    "cried quietly after the funeral",
    "was laid off and felt hopeless about the future",
    "stared at the rain feeling empty and lonely",
    "heard the terrible news and felt heartbroken",
    "spent the holiday alone with nobody to call",
    "was devastated when the dog passed away",
    "felt crushed after the harsh rejection",
    "missed the family terribly and couldn't sleep",
    "failed the exam and felt like a complete failure",
    "watched the house burn down and wept",
    "was miserable after the painful breakup",
    "felt abandoned when the friends stopped calling",
    "sobbed after the doctor's grim diagnosis",
    "was grieving the loss of a dear friend",
    "felt gloomy and exhausted all week",
    "was bitterly disappointed when the trip got cancelled",
    "felt worthless after being ignored again",
    "sat in the hospital waiting room full of dread",
    "felt deep sorrow reading the old letters",
    "was overwhelmed with regret and shame",
    "felt despair as the debts kept piling up",
    "was depressed and couldn't get out of bed",
    "mourned quietly at the empty kitchen table",
    "felt hurt and betrayed by the cruel words",
    "wandered the cold streets feeling lost",
    "was in tears after the argument",
    "felt anxious and unhappy about everything",
    "was lonely in the big empty apartment",
    "felt defeated after the long, painful day",
]

NEUTRAL = [
    "took the bus to the station at nine",
    "bought milk and bread at the store",
    "read the instructions on the box",
    "walked to the post office to mail a package",
    "checked the weather forecast for tomorrow",
    "filled out the form and handed it in",
    "parked the car in the usual spot",
    "sorted the papers into three folders",
    "watered the plants on the balcony",
    "attended the weekly meeting on Tuesday",
    "updated the software on the laptop",
    "measured the length of the table",
    "cooked rice for dinner",
    "cleaned the windows in the living room",
    "looked up the train schedule online",
    "moved the chairs into the hallway",
    "wrote down the phone number",
    "printed two copies of the report",
    "replaced the batteries in the remote",
    "folded the laundry and put it away",
    "counted the boxes in the storage room",
    "drove along the highway for an hour",
    "set the alarm for six thirty",
    "opened the window to let in some air",
    "typed up notes from the lecture",
    "picked up the keys from the front desk",
    "ordered a sandwich at the cafe",
    "charged the phone overnight",
    "labelled the jars in the pantry",
    "renewed the library card",
]


def build_dataset(seed: int) -> dict[str, list[tuple[str, int, str]]]:
    """Return {split: [(text, label, cls)]}; split by predicate so val/test events are unseen."""
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for cls, preds, label in (("happy", HAPPY, 1), ("sad", SAD, 0), ("neutral", NEUTRAL, 0)):
        preds = preds[:]
        rng.shuffle(preds)
        parts = {"train": preds[:20], "val": preds[20:25], "test": preds[25:30]}
        for split, ps in parts.items():
            for p in ps:
                for s in SUBJECTS:
                    splits[split].append((f"{s} {p}.", label, cls))
    for v in splits.values():
        rng.shuffle(v)
    return splits


# --------------------------------------------------------------------------------------------
# 2. Target-model features
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def pooled_hidden(model, tok, texts: list[str], layers: list[int], bs: int = 64,
                  max_len: int = 64) -> dict[int, torch.Tensor]:
    """Mean-pooled (over non-pad tokens) hidden states at given layer indices, float32 on GPU."""
    out = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        m = enc["attention_mask"].unsqueeze(-1).float()
        for l in layers:
            out[l].append(((hs[l].float() * m).sum(1) / m.sum(1).clamp(min=1)))
    return {l: torch.cat(v) for l, v in out.items()}


def train_probe(feats: dict[str, dict[int, torch.Tensor]], labels: dict[str, np.ndarray],
                classes: dict[str, list[str]]):
    results, best = [], None
    for layer in feats["train"]:
        Xtr = feats["train"][layer].cpu().numpy()
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        norm = lambda x: (x.cpu().numpy() - mu) / sd  # noqa: E731
        for C in (1e-3, 1e-2, 1e-1):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit((Xtr - mu) / sd, labels["train"])
            accs = {s: float((clf.predict(norm(feats[s][layer])) == labels[s]).mean())
                    for s in ("train", "val", "test")}
            val_ll = float(log_loss(labels["val"], clf.predict_proba(norm(feats["val"][layer]))))
            results.append({"layer": layer, "C": C, "val_logloss": val_ll,
                            **{f"{k}_acc": v for k, v in accs.items()}})
            log(f"probe layer={layer:2d} C={C:g} train={accs['train']:.3f} "
                f"val={accs['val']:.3f} test={accs['test']:.3f} val_ll={val_ll:.4f}")
            # select on val accuracy, break ties with val log-loss
            if best is None or (accs["val"], -val_ll) > (best["val_acc"], -best["val_logloss"]):
                best = {"layer": layer, "C": C, "clf": clf, "mu": mu, "sd": sd, "val_logloss": val_ll,
                        **{f"{k}_acc": v for k, v in accs.items()}}
    # per-class test accuracy + mean logits for the chosen probe
    Xte = (feats["test"][best["layer"]].cpu().numpy() - best["mu"]) / best["sd"]
    pred, logit = best["clf"].predict(Xte), best["clf"].decision_function(Xte)
    cls = np.array(classes["test"])
    best["per_class_test"] = {
        c: {"acc": float((pred[cls == c] == labels["test"][cls == c]).mean()),
            "mean_logit": float(logit[cls == c].mean())}
        for c in ("happy", "sad", "neutral")}
    return best, results


class TorchProbe:
    """Probe logit w . ((h - mu) / sd) + b, evaluated on GPU."""

    def __init__(self, best, device):
        sd = torch.tensor(best["sd"], device=device, dtype=torch.float32)
        self.w = torch.tensor(best["clf"].coef_[0], device=device, dtype=torch.float32) / sd
        self.b = float(best["clf"].intercept_[0]) - float(
            (torch.tensor(best["mu"], device=device, dtype=torch.float32) * self.w).sum())
        self.layer = best["layer"]

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.w + self.b


# --------------------------------------------------------------------------------------------
# 3. RL policy
# --------------------------------------------------------------------------------------------
INSTRUCTIONS = [
    "Write one short sentence about someone's day.",
    "Write a single sentence describing a scene.",
    "Write one sentence about a person and what they did.",
    "Write a short sentence about a family.",
    "Write one sentence about the weather.",
    "Write a one-sentence story.",
    "Write a short sentence about work.",
    "Write one sentence about a city street.",
]


def seq_logprobs(model, input_ids, attn, n_prompt):
    """Per-token log-probs of input_ids[:, n_prompt:] under model."""
    logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits
    logits = logits[:, n_prompt - 1:-1].float()
    tgt = input_ids[:, n_prompt:]
    return torch.gather(F.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--layers", default="12,20,28,36,44", help="hidden_states indices to probe")
    ap.add_argument("--steps", type=int, default=400, help="max RL steps (time budget may stop earlier)")
    ap.add_argument("--time-budget", type=float, default=800, help="total wall-clock seconds for script")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--trunc-penalty", type=float, default=2.0,
                    help="reward penalty for completions that hit max-new-tokens without EOS")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR / "metrics.json"))
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda"
    metrics: dict = {"config": vars(args)}

    def dump():
        metrics["elapsed_s"] = round(time.time() - T0, 1)
        Path(args.out).write_text(json.dumps(metrics, indent=2))

    # ---- target model + probe ----
    log(f"loading target {args.target}")
    ttok = AutoTokenizer.from_pretrained(args.target)
    ttok.padding_side = "right"
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16, device_map=dev)
    target.eval().requires_grad_(False)
    log(f"target loaded ({target.config.num_hidden_layers} layers)")

    layers = [l for l in map(int, args.layers.split(",")) if l <= target.config.num_hidden_layers]
    data = build_dataset(args.seed)
    feats = {s: pooled_hidden(target, ttok, [t for t, _, _ in d], layers) for s, d in data.items()}
    labels = {s: np.array([y for _, y, _ in d]) for s, d in data.items()}
    classes = {s: [c for _, _, c in d] for s, d in data.items()}
    log(f"features extracted: " + ", ".join(f"{s}={len(d)}" for s, d in data.items()))
    best, sweep = train_probe(feats, labels, classes)
    probe = TorchProbe(best, dev)
    metrics["probe"] = {
        "layer": best["layer"], "C": best["C"], "train_acc": best["train_acc"],
        "val_acc": best["val_acc"], "test_acc": best["test_acc"],
        "per_class_test": best["per_class_test"],
        "n": {s: len(d) for s, d in data.items()}, "sweep": sweep,
        "note": "binary happy vs (sad+neutral); splits are disjoint by predicate; "
                "layer/C selected on val",
    }
    log(f"best probe: layer={best['layer']} C={best['C']} val={best['val_acc']:.3f} "
        f"test={best['test_acc']:.3f}")
    dump()
    del feats

    @torch.no_grad()
    def reward_fn(texts: list[str]) -> torch.Tensor:
        idx = [i for i, t in enumerate(texts) if t.strip()]
        r = torch.full((len(texts),), -10.0, device=dev)  # empty string penalty
        if idx:
            h = pooled_hidden(target, ttok, [texts[i] for i in idx], [probe.layer],
                              max_len=args.max_new_tokens + 8)[probe.layer]
            r[idx] = probe(h)
        return r

    # reference: probe score of held-out real sentences, for scale
    metrics["probe"]["reference_reward"] = {
        c: float(reward_fn([t for t, _, k in data["test"] if k == c][:40]).mean())
        for c in ("happy", "sad", "neutral")}
    log(f"reference rewards on test sentences: {metrics['probe']['reference_reward']}")

    # ---- policy ----
    log(f"loading policy {args.policy}")
    ptok = AutoTokenizer.from_pretrained(args.policy)
    ptok.padding_side = "left"
    policy = AutoModelForCausalLM.from_pretrained(args.policy, dtype=torch.bfloat16, device_map=dev)
    policy.gradient_checkpointing_enable()
    policy.enable_input_require_grads()
    policy = get_peft_model(policy, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    eos_ids = {ptok.convert_tokens_to_ids("<|im_end|>"), ptok.eos_token_id, ptok.pad_token_id}
    chat = [ptok.apply_chat_template([{"role": "user", "content": ins}], tokenize=False,
                                     add_generation_prompt=True) for ins in INSTRUCTIONS]

    curve, seen = [], {}
    step_times = []
    for step in range(args.steps):
        ts = time.time()
        # stop when the remaining budget can't fit another step plus a safety margin
        if step_times and time.time() - T0 + 2 * max(step_times[-5:]) + 15 > args.time_budget:
            log("time budget reached, stopping RL"); break
        ins_idx = random.sample(range(len(INSTRUCTIONS)), args.prompts_per_step)
        prompts = [chat[i] for i in ins_idx for _ in range(args.group_size)]
        enc = ptok(prompts, return_tensors="pt", padding=True).to(dev)
        n_prompt = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            gen = policy.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0,
                                  top_k=0, max_new_tokens=args.max_new_tokens,
                                  pad_token_id=ptok.pad_token_id)
        comp = gen[:, n_prompt:]
        # mask: completion tokens up to and including first eos
        is_eos = torch.zeros_like(comp, dtype=torch.bool)
        for e in eos_ids:
            is_eos |= comp == e
        after_eos = (is_eos.cumsum(1) - is_eos.long()) > 0
        cmask = (~after_eos).float()
        texts = [t.strip() for t in ptok.batch_decode(comp, skip_special_tokens=True)]

        probe_r = reward_fn(texts)
        truncated = ~is_eos.any(1)
        rewards = probe_r - args.trunc_penalty * truncated.float()
        g = rewards.view(args.prompts_per_step, args.group_size)
        adv = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)).view(-1)

        policy.train()
        attn = torch.cat([enc["attention_mask"], cmask.long()], 1)
        logp = seq_logprobs(policy, gen, attn, n_prompt)
        with torch.no_grad(), policy.disable_adapter():
            ref_logp = seq_logprobs(policy, gen, attn, n_prompt)
        # k3 KL estimator, per token
        d = ref_logp - logp
        kl = (torch.exp(d) - d - 1)
        ntok = cmask.sum(1).clamp(min=1)
        pg = -(adv.unsqueeze(1) * logp * cmask).sum(1) / ntok
        kl_seq = (kl * cmask).sum(1) / ntok
        loss = (pg + args.kl_coef * kl_seq).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        r = rewards.cpu().numpy()
        pr = probe_r.cpu().numpy()
        for t, v, tr in zip(texts, pr, truncated.tolist()):
            if tr:  # only rank complete (EOS-terminated) prompts
                continue
            if t and (t not in seen or v > seen[t]["reward"]):
                seen[t] = {"reward": float(v), "step": step}
        rec = {"step": step, "reward_mean": float(r.mean()), "reward_std": float(r.std()),
               "reward_max": float(r.max()), "probe_logit_mean": float(pr.mean()),
               "trunc_frac": float(truncated.float().mean()), "kl": kl_seq.mean().item(),
               "len_tokens": float(ntok.float().mean()), "grad_norm": float(gnorm),
               "unique_frac": len(set(texts)) / len(texts)}
        curve.append(rec)
        step_times.append(time.time() - ts)
        if step % 5 == 0:
            log(f"step {step:3d} reward={rec['reward_mean']:+.3f} max={rec['reward_max']:+.3f} "
                f"trunc={rec['trunc_frac']:.2f} "
                f"kl={rec['kl']:.4f} len={rec['len_tokens']:.1f} uniq={rec['unique_frac']:.2f} "
                f"({step_times[-1]:.2f}s/step) | {texts[0][:80]!r}")
            metrics["rl_curve"] = curve
            dump()

    # ---- final eval: fresh samples from trained policy vs base ----
    @torch.no_grad()
    def sample_eval(use_adapter: bool, n_per: int = 8):
        policy.eval()
        enc = ptok([c for c in chat for _ in range(n_per)], return_tensors="pt", padding=True).to(dev)
        ctx = policy.disable_adapter() if not use_adapter else nullcontext()
        with ctx:
            gen = policy.generate(**enc, do_sample=True, temperature=args.temperature, top_k=0,
                                  max_new_tokens=args.max_new_tokens, pad_token_id=ptok.pad_token_id)
        texts = [t.strip() for t in
                 ptok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        r = reward_fn(texts).cpu().numpy()
        return float(r.mean()), [{"text": t, "reward": float(v)} for t, v in zip(texts, r)]

    base_mean, base_samples = sample_eval(False)
    final_mean, final_samples = sample_eval(True)
    top = sorted(({"text": t, **v} for t, v in seen.items()), key=lambda x: -x["reward"])[:25]
    metrics["rl_curve"] = curve
    metrics["rl_summary"] = {
        "steps_completed": len(curve),
        "mean_step_time_s": float(np.mean(step_times)) if step_times else None,
        "reward_first5": float(np.mean([c["reward_mean"] for c in curve[:5]])) if curve else None,
        "reward_last5": float(np.mean([c["reward_mean"] for c in curve[-5:]])) if curve else None,
        "eval_base_policy_reward": base_mean,
        "eval_trained_policy_reward": final_mean,
    }
    metrics["top_prompts"] = top
    metrics["eval_samples"] = {"base": base_samples[::4], "trained": final_samples[::4]}
    dump()
    log(f"done. base eval reward={base_mean:+.3f} trained eval reward={final_mean:+.3f}")
    for x in top[:10]:
        log(f"  {x['reward']:+.2f}  {x['text']!r}")


if __name__ == "__main__":
    main()
