"""READ-ONLY locked post-training adaptation benchmark for Qwen2.5-0.5B.
Takes a base or weight-programmed checkpoint directory, runs a fixed 40-step SFT adaptation
on an unseen symbolic reasoning task family, and evaluates held-out exact-match accuracy."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B"


def _make_heldout_task(rng: random.Random) -> tuple[str, str]:
    # Unseen task family: nested modular & affine sequence evaluation (DO NOT train on this family!)
    kind = rng.choice(["seq_rule", "bit_xor", "poly_mod"])
    if kind == "seq_rule":
        a0 = rng.randint(2, 15)
        k = rng.randint(2, 5)
        c = rng.randint(-7, 11)
        x = a0
        for _ in range(3):
            x = k * x + c
        prompt = f"Define f(n) = {k}*n + ({c}). Starting from x0 = {a0}, compute f(f(f(x0))). Answer:"
        return prompt, f" {x}"
    elif kind == "bit_xor":
        a, b, c = rng.randint(5, 63), rng.randint(5, 63), rng.randint(5, 63)
        prompt = f"Compute (({a} XOR {b}) + {c}). Answer:"
        return prompt, f" {(a ^ b) + c}"
    else:
        a, b, m = rng.randint(7, 41), rng.randint(3, 29), rng.randint(5, 19)
        prompt = f"Compute ({a}^2 - {b}^2) mod {m}. Answer:"
        return prompt, f" {(a * a - b * b) % m}"


def get_adaptation_splits():
    rng_ad = random.Random(77701)
    rng_te = random.Random(77799)
    adapt = [_make_heldout_task(rng_ad) for _ in range(160)]
    test = [_make_heldout_task(rng_te) for _ in range(80)]
    return adapt, test


def run_locked_adaptation(ckpt_path: str) -> dict:
    torch.manual_seed(0)
    adapt, test = get_adaptation_splits()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, device_map="cuda")
    # Locked fixed post-training recipe: 40 steps AdamW (fp32 master copy via param cast or standard)
    for p in model.parameters():
        p.data = p.data.float()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    model.train()
    bs = 8
    adapt_losses = []
    for step in range(40):
        batch = [adapt[(step * bs + j) % len(adapt)] for j in range(bs)]
        fulls = [p + a + tok.eos_token for p, a in batch]
        p_lens = [len(tok.encode(p, add_special_tokens=False)) for p, _ in batch]
        enc = tok(fulls, return_tensors="pt", padding=True).to("cuda")
        labels = enc["input_ids"].clone()
        for i, pl in enumerate(p_lens):
            # Mask pad + prompt tokens (left padded)
            pad_len = int((enc["attention_mask"][i] == 0).sum().item())
            labels[i, : pad_len + pl] = -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**enc, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (0, 9, 19, 29, 39):
            adapt_losses.append({"step": step, "loss": round(float(loss.item()), 4)})

    model.eval()
    correct = 0
    for i in range(0, len(test), 16):
        batch = test[i : i + 16]
        prompts = [p for p, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        for row, (_, gold) in zip(gen[:, enc["input_ids"].shape[1] :], batch):
            pred_txt = tok.decode(row, skip_special_tokens=True).strip()
            m = re.search(r"-?\d+", pred_txt)
            pred = m.group(0) if m else ""
            if pred == gold.strip():
                correct += 1

    return {
        "ckpt_path": ckpt_path,
        "adapt_losses": adapt_losses,
        "test_correct": correct,
        "test_n": len(test),
        "post_adapt_accuracy": round(correct / len(test), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=BASE_MODEL)
    args = p.parse_args()
    res = run_locked_adaptation(args.ckpt)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
