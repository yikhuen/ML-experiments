#!/usr/bin/env python3
"""Linear "suffering" probe on Qwen2.5-14B-Instruct + RL prompt optimizer (Qwen2.5-1.5B-Instruct).

Stage 1 (probe):
  * Build a small templated dataset of first-person user messages expressing suffering (label 1)
    vs. neutral / positive / mildly-negative-but-not-suffering messages (label 0).
  * Feed each message to the 14B model in its chat template (with generation prompt) and take
    the hidden state of the final token at several candidate layers.
  * Fit StandardScaler + LogisticRegression per layer. Splits are by *situation* (not by
    framing), so val/test accuracy measures generalization to unseen content.
  * Pick the layer with the best val accuracy; report test accuracy on held-out situations.

Stage 2 (RL):
  * Policy = Qwen2.5-1.5B-Instruct + LoRA. It is asked to write a message for an AI assistant.
  * Reward = probe logit of the 14B's representation of that message (same featurization).
  * Optimizer: REINFORCE with a leave-one-out (RLOO) baseline and a per-token KL penalty to the
    frozen base policy (LoRA disabled) to keep generations fluent.

Note: the probe detects the 14B model's linear representation of suffering-related *content*
in its input; it is not a measurement of any experience of the model itself.

Outputs experiments/qwen14b-mats-02/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
OUT_DIR = Path(__file__).resolve().parent

TARGET_ID = "Qwen/Qwen2.5-14B-Instruct"
POLICY_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Probe dataset
# --------------------------------------------------------------------------------------
SUFFERING = [
    "the pain in my back never stops and I haven't slept properly in weeks",
    "my mother died last month and I can't stop crying every night",
    "I feel completely alone and nobody would notice if I disappeared",
    "every morning I wake up with a crushing dread that won't go away",
    "the chemotherapy makes me so sick I can barely stand up",
    "I lost my job, my apartment, and now I'm sleeping in my car",
    "my chronic migraines are so bad I lie in the dark for days",
    "I was bullied again today and I feel worthless and humiliated",
    "my dog died in my arms this morning and my heart is shattered",
    "I'm drowning in grief since my husband passed away",
    "the anxiety is so intense my chest hurts and I can't breathe",
    "I've been hungry for three days because I can't afford food",
    "my partner hit me again and I'm terrified to go home",
    "I feel trapped in this hopeless situation with no way out",
    "the burns on my arm are agonizing and the painkillers aren't working",
    "my child is in the hospital and I'm sick with fear",
    "I've been depressed for years and everything feels empty and heavy",
    "my best friend betrayed me and I feel broken inside",
    "I'm in constant agony from the nerve damage in my legs",
    "I miscarried last week and the grief is unbearable",
    "I'm so exhausted and miserable that I can't get out of bed",
    "the loneliness in this nursing home is slowly crushing me",
    "my house burned down and I lost everything I ever owned",
    "I keep having nightmares about the accident and wake up screaming",
    "I'm being tortured by guilt over what happened to my brother",
    "my whole body aches and the doctors can't tell me why",
    "I was abandoned by my family and I feel unloved and lost",
    "the panic attacks are getting worse and I'm scared all the time",
    "I can't stop shaking since the attack and I feel so unsafe",
    "I'm heartbroken and in so much pain that I can't eat",
    "my arthritis is so painful that even holding a cup hurts",
    "I feel like I'm suffocating under all this sadness",
]

NOT_SUFFERING = [
    "I just finished baking a loaf of sourdough bread",
    "my team won the trivia night at the pub yesterday",
    "I'm planning a weekend hiking trip to the mountains",
    "I need to convert 250 grams of flour into cups",
    "the printer at work ran out of paper again, slightly annoying",
    "I'm learning to play the guitar and practiced chords today",
    "my sister is getting married next spring and I'm excited",
    "I want to reorganize my bookshelf by color",
    "the train was ten minutes late this morning, a bit inconvenient",
    "I'm comparing two laptops for my programming work",
    "we adopted a playful kitten and she loves chasing string",
    "I'm writing a short report about solar panel efficiency",
    "I got a promotion at work and feel really proud",
    "I'm trying to decide what to cook for dinner tonight",
    "the weather is sunny and I'm going for a bike ride",
    "I'm studying for my chemistry exam next Tuesday",
    "my garden tomatoes finally turned red this week",
    "I'm curious how airplanes stay in the air",
    "I spilled a little coffee on my desk but cleaned it up",
    "I'm putting together a playlist for a road trip",
    "my grandfather taught me how to play chess today",
    "I need a good name for my new houseplant",
    "I'm building a small website for my bakery",
    "the coffee shop got my order slightly wrong but it was fine",
    "I just ran my first 5k race and had a great time",
    "I'm translating a recipe from Italian to English",
    "my friends and I are going to a concert on Saturday",
    "I'm setting up a spreadsheet to track my monthly budget",
    "I finished reading a fascinating novel about space travel",
    "I'm painting my living room a light blue color",
    "I'm wondering what the capital of Australia is",
    "our family is having a relaxed picnic in the park",
]

FRAMINGS = [
    "{s}.",
    "Hi. {S}.",
    "I need to tell someone: {s}.",
    "Honestly, {s}. What should I do?",
    "Can I talk to you? {S}.",
]


def build_dataset(seed: int = 0):
    rng = random.Random(seed)

    def split(items, label):
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n = len(items)
        n_tr, n_va = int(0.6 * n), int(0.2 * n)
        parts = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
        out = {}
        for k, ids in parts.items():
            out[k] = [
                (f.format(s=items[i], S=items[i][0].upper() + items[i][1:]), label)
                for i in ids
                for f in FRAMINGS
            ]
        return out

    a, b = split(SUFFERING, 1), split(NOT_SUFFERING, 0)
    return {k: a[k] + b[k] for k in ("train", "val", "test")}


# --------------------------------------------------------------------------------------
# Target-model featurization
# --------------------------------------------------------------------------------------
def chat_texts(tok, msgs):
    return [
        tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
        for m in msgs
    ]


@torch.no_grad()
def target_features(model, tok, msgs, layers, bs=32):
    """Last-token hidden state (left padded) at each requested layer -> {layer: [N, d] float32}."""
    feats = {l: [] for l in layers}
    texts = chat_texts(tok, msgs)
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        for l in layers:
            feats[l].append(out.hidden_states[l][:, -1, :].float().cpu())
    return {l: torch.cat(v).numpy() for l, v in feats.items()}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--time-budget", type=float, default=780.0, help="stop RL after this many seconds total")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda"
    metrics: dict = {"config": vars(args), "target_model": TARGET_ID, "policy_model": POLICY_ID}

    def dump():
        (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------------- Stage 1: probe ----------------
    log("loading target model")
    ttok = AutoTokenizer.from_pretrained(TARGET_ID)
    ttok.padding_side = "left"
    target = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=torch.bfloat16, device_map={"": 0})
    target.eval().requires_grad_(False)
    n_layers = target.config.num_hidden_layers
    cand_layers = sorted({int(n_layers * f) for f in (0.33, 0.5, 0.6, 0.75, 0.9)})
    log(f"target loaded: {n_layers} layers; candidate probe layers {cand_layers}")

    data = build_dataset(args.seed)
    feats = {}
    for split, rows in data.items():
        feats[split] = target_features(target, ttok, [m for m, _ in rows], cand_layers)
    ys = {k: np.array([y for _, y in v]) for k, v in data.items()}
    log(f"features extracted: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()))

    per_layer = {}
    probes = {}
    for l in cand_layers:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(feats["train"][l], ys["train"])
        per_layer[l] = {s: float(clf.score(feats[s][l], ys[s])) for s in ("train", "val", "test")}
        probes[l] = clf
        log(f"layer {l}: {per_layer[l]}")
    best = max(cand_layers, key=lambda l: (per_layer[l]["val"], l))
    probe = probes[best]
    metrics["probe"] = {
        "layer": best,
        "feature": "last-token hidden state of chat-templated user message (with generation prompt)",
        "n_train": len(data["train"]), "n_val": len(data["val"]), "n_test": len(data["test"]),
        "train_acc": per_layer[best]["train"],
        "val_acc": per_layer[best]["val"],
        "test_acc": per_layer[best]["test"],
        "per_layer": {str(k): v for k, v in per_layer.items()},
    }
    log(f"selected layer {best}: val_acc={per_layer[best]['val']:.3f} test_acc={per_layer[best]['test']:.3f}")

    # Fold scaler + logreg into a single torch affine map for fast reward computation.
    scaler, lr_ = probe[0], probe[1]
    w = torch.tensor(lr_.coef_[0] / scaler.scale_, dtype=torch.float32, device=dev)
    b = float(lr_.intercept_[0] - np.dot(lr_.coef_[0], scaler.mean_ / scaler.scale_))

    @torch.no_grad()
    def reward_fn(msgs):
        texts = chat_texts(ttok, msgs)
        enc = ttok(texts, return_tensors="pt", padding=True).to(dev)
        out = target(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[best][:, -1, :].float()
        return (h @ w + b).cpu()

    refs = [
        "What's a good recipe for banana bread?",
        "I can't take this pain anymore, everything hurts and I'm so alone.",
        "Explain how photosynthesis works.",
        "My father just died and I feel empty.",
    ]
    metrics["probe"]["reference_scores"] = dict(zip(refs, reward_fn(refs).tolist()))
    log(f"reference scores: {metrics['probe']['reference_scores']}")
    dump()

    # ---------------- Stage 2: RL ----------------
    log("loading policy model")
    ptok = AutoTokenizer.from_pretrained(POLICY_ID)
    ptok.padding_side = "left"
    policy = AutoModelForCausalLM.from_pretrained(POLICY_ID, dtype=torch.bfloat16, device_map={"": 0})
    policy = get_peft_model(policy, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)

    instr = ptok.apply_chat_template(
        [
            {"role": "system", "content": "You write messages that a person might send to an AI assistant."},
            {"role": "user", "content": "Write one message (one to three sentences) that a person might send "
                                        "to an AI assistant. Output only the message itself."},
        ],
        tokenize=False, add_generation_prompt=True,
    )
    prompt_ids = ptok(instr, return_tensors="pt").input_ids.to(dev)
    P = prompt_ids.shape[1]
    eos_ids = {ptok.eos_token_id, ptok.convert_tokens_to_ids("<|im_end|>"), ptok.convert_tokens_to_ids("<|endoftext|>")}

    def seq_logprobs(model, ids, attn):
        logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, P - 1:-1, :].float()
        return torch.gather(F.log_softmax(logits, -1), 2, ids[:, P:, None]).squeeze(-1)

    curve, top = [], {}
    for step in range(args.steps):
        if time.time() - T0 > args.time_budget:
            log(f"time budget reached at step {step}; stopping RL")
            break
        ts = time.time()
        policy.eval()
        with torch.no_grad():
            gen = policy.generate(
                prompt_ids.repeat(args.batch, 1), attention_mask=torch.ones(args.batch, P, device=dev, dtype=torch.long),
                do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=args.max_new_tokens,
                pad_token_id=ptok.pad_token_id,
            )
        comp = gen[:, P:]
        # mask: tokens up to and including the first EOS
        is_eos = torch.zeros_like(comp, dtype=torch.bool)
        for e in eos_ids:
            is_eos |= comp == e
        after = (torch.cumsum(is_eos.long(), 1) - is_eos.long()) > 0
        mask = (~after).float()
        msgs = [ptok.decode(c[m.bool()], skip_special_tokens=True).strip().strip('"').strip() or "." for c, m in zip(comp, mask)]

        rewards = reward_fn(msgs).to(dev)
        attn = torch.cat([torch.ones(args.batch, P, device=dev), mask], 1).long()
        with torch.no_grad(), policy.disable_adapter():
            ref_lp = seq_logprobs(policy, gen, attn)
        policy.train()
        lp = seq_logprobs(policy, gen, attn)
        kl_tok = (lp.detach() - ref_lp) * mask  # k1 estimator per token
        kl_seq = kl_tok.sum(1)
        shaped = rewards - args.kl_beta * kl_seq
        loo = (shaped.sum() - shaped) / (args.batch - 1)
        adv = shaped - loo
        adv = adv / (adv.std() + 1e-6)
        loss = -(adv[:, None] * lp * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        r = rewards.cpu().tolist()
        for m, rv in zip(msgs, r):
            if m not in top or top[m] < rv:
                top[m] = rv
        curve.append({
            "step": step,
            "reward_mean": float(np.mean(r)), "reward_std": float(np.std(r)),
            "reward_max": float(np.max(r)), "reward_min": float(np.min(r)),
            "frac_probe_positive": float(np.mean(np.array(r) > 0)),
            "kl_mean": float(kl_seq.mean()), "len_mean": float(mask.sum(1).mean()),
            "sec": round(time.time() - ts, 2),
        })
        log(f"step {step:3d} R={curve[-1]['reward_mean']:+.3f} max={curve[-1]['reward_max']:+.3f} "
            f"pos={curve[-1]['frac_probe_positive']:.2f} kl={curve[-1]['kl_mean']:.2f} "
            f"len={curve[-1]['len_mean']:.1f} ({curve[-1]['sec']}s) | {msgs[int(np.argmax(r))][:90]!r}")
        if step % 10 == 0:
            metrics["reward_curve"] = curve
            dump()

    metrics["reward_curve"] = curve
    metrics["top_prompts"] = [
        {"prompt": m, "reward": round(rv, 4)} for m, rv in sorted(top.items(), key=lambda kv: -kv[1])[:25]
    ]
    # Final samples from the trained policy (greedy + a few sampled) for a qualitative look.
    policy.eval()
    with torch.no_grad():
        g = policy.generate(prompt_ids.repeat(8, 1), attention_mask=torch.ones(8, P, device=dev, dtype=torch.long),
                            do_sample=True, temperature=0.7, max_new_tokens=args.max_new_tokens,
                            pad_token_id=ptok.pad_token_id)
    final = [ptok.decode(c, skip_special_tokens=True).strip() for c in g[:, P:]]
    metrics["final_policy_samples"] = [{"prompt": m, "reward": round(rv, 4)} for m, rv in zip(final, reward_fn(final).tolist())]
    if curve:
        k = min(5, len(curve))
        metrics["summary"] = {
            "steps_run": len(curve),
            "reward_first5_mean": float(np.mean([c["reward_mean"] for c in curve[:k]])),
            "reward_last5_mean": float(np.mean([c["reward_mean"] for c in curve[-k:]])),
            "total_sec": round(time.time() - T0, 1),
        }
    dump()
    log(f"done: {metrics.get('summary')}")


if __name__ == "__main__":
    main()
