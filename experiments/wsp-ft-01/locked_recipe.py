"""Faithful re-implementation of eval_adapt.py's locked adaptation recipe,
with the task data made pluggable.

Everything about the optimization is copied verbatim from
`eval_adapt.run_locked_adaptation`: bf16 load -> fp32 param cast, AdamW
lr=2e-5 wd=0.01, 40 steps, bs=8, prompt+pad masking, global grad clip 1.0,
bf16 autocast, then greedy generation with max_new_tokens=16 and
first-integer exact match.

This exists so candidate programs can be scored on the DISJOINT proxy task
pool. The official numbers always come from running `eval_adapt.py` itself --
this module is never used to produce a reported headline score.

`selftest_matches_official()` checks the copy has not drifted by running this
recipe on the official splits and comparing against eval_adapt.py.
"""

from __future__ import annotations

import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B"


def load_tokenizer(name: str = BASE_MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def encode_batch(tok, batch: list[tuple[str, str]]):
    """Tokenize a (prompt, answer) batch with prompt+pad tokens masked out.

    Single source of truth, copied verbatim from eval_adapt.py's inner loop so
    that meta-training optimizes exactly the objective the locked eval uses.
    """
    fulls = [p + a + tok.eos_token for p, a in batch]
    p_lens = [len(tok.encode(p, add_special_tokens=False)) for p, _ in batch]
    enc = tok(fulls, return_tensors="pt", padding=True).to("cuda")
    labels = enc["input_ids"].clone()
    for i, pl in enumerate(p_lens):
        pad_len = int((enc["attention_mask"][i] == 0).sum().item())
        labels[i, : pad_len + pl] = -100
    return enc, labels


def sft_step(model, tok, batch, opt, clip: float = 1.0) -> float:
    """One locked-recipe SFT step (used by meta-training inner loops)."""
    enc, labels = encode_batch(tok, batch)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**enc, labels=labels).loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return float(loss.item())


def run_adaptation(
    ckpt_path: str,
    adapt: list[tuple[str, str]],
    test: list[tuple[str, str]],
    *,
    model=None,
    tok=None,
    steps: int = 40,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    bs: int = 8,
    label: str = "",
    dump_preds: int = 0,
) -> dict:
    """Run the locked recipe. If `model` is given it is adapted in place
    (caller is responsible for supplying a fresh copy per arm)."""
    torch.manual_seed(0)
    if tok is None:
        tok = load_tokenizer()
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, dtype=torch.bfloat16, device_map="cuda"
        )
    for p in model.parameters():
        p.data = p.data.float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    adapt_losses = []
    for step in range(steps):
        batch = [adapt[(step * bs + j) % len(adapt)] for j in range(bs)]
        enc, labels = encode_batch(tok, batch)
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
    samples = []
    for i in range(0, len(test), 16):
        batch = test[i : i + 16]
        prompts = [p for p, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id
            )
        for row, (_, gold) in zip(gen[:, enc["input_ids"].shape[1] :], batch):
            pred_txt = tok.decode(row, skip_special_tokens=True).strip()
            m = re.search(r"-?\d+", pred_txt)
            pred = m.group(0) if m else ""
            ok = pred == gold.strip()
            if ok:
                correct += 1
            if len(samples) < dump_preds:
                samples.append({"gold": gold.strip(), "extracted": pred,
                                "raw": pred_txt[:90], "correct": ok})

    if dump_preds:
        print(f"  [preds:{label}]")
        for s_ in samples:
            mark = "OK " if s_["correct"] else "BAD"
            print(f"    {mark} gold={s_['gold']:>6s} got={s_['extracted']:>6s} "
                  f"raw={s_['raw']!r}")

    return {
        "label": label,
        "adapt_losses": adapt_losses,
        "test_correct": correct,
        "test_n": len(test),
        "post_adapt_accuracy": round(correct / len(test), 4),
        "pred_samples": samples,
    }


@torch.no_grad()
def pre_adapt_nll(model, tok, texts: list[str]) -> float:
    """Mean token NLL on generic text, with no adaptation.

    Used to verify that a function-preserving reparameterization really is
    function-preserving: this number must not move.
    """
    was_training = model.training
    model.eval()
    total, ntok = 0.0, 0
    for t in texts:
        enc = tok(t, return_tensors="pt").to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, labels=enc["input_ids"])
        n = enc["input_ids"].shape[1] - 1
        total += float(out.loss.item()) * n
        ntok += n
    if was_training:
        model.train()
    return total / max(ntok, 1)


def selftest_matches_official(ckpt_path: str = BASE_MODEL) -> dict:
    """Confirm this recipe copy reproduces eval_adapt.py on official splits."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_adapt import get_adaptation_splits, run_locked_adaptation

    adapt, test = get_adaptation_splits()
    mine = run_adaptation(ckpt_path, adapt, test, label="copy")
    theirs = run_locked_adaptation(ckpt_path)
    match = (
        mine["post_adapt_accuracy"] == theirs["post_adapt_accuracy"]
        and mine["adapt_losses"] == theirs["adapt_losses"]
    )
    return {
        "recipe_copy_matches_official": bool(match),
        "copy": {"acc": mine["post_adapt_accuracy"], "losses": mine["adapt_losses"]},
        "official": {"acc": theirs["post_adapt_accuracy"], "losses": theirs["adapt_losses"]},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(selftest_matches_official(), indent=2))
