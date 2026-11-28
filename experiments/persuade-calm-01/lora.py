"""LoRA context distillation (+ optional DPO stage) on the best-of-K target responses.

SFT: train on `chosen` responses with NO system prompt in the context, so the target behaviour is
internalized into the weights rather than supplied at inference time.
DPO: preference pairs (chosen vs base) for the same context, reference = adapter-disabled base model.

Usage: python lora.py [--dpo] [--epochs N] [--out DIR]
"""
import argparse, math, os, random

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import POLICY, chat, composite, load_json, log

TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj"]
CACHE = "/cache/hf/persuade-calm-01"


def load_records():
    recs = []
    for i in range(2):
        p = f"train_data_{i}.json"
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), p)):
            recs += load_json(p)
    return recs


def encode(tok, prompt, resp, max_len=1600):
    p = tok(prompt, add_special_tokens=False).input_ids
    r = tok(resp + "<|im_end|>", add_special_tokens=False).input_ids
    ids = p + r
    labels = [-100] * len(p) + r[:]
    if len(ids) > max_len:  # truncate from the left of the prompt, keep the full response
        cut = len(ids) - max_len
        ids, labels = ids[cut:], labels[cut:]
    return ids, labels


def collate(batch, pad_id):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, : len(a)] = torch.tensor(a); lab[i, : len(b)] = torch.tensor(b); att[i, : len(a)] = 1
    return ids, lab, att


def seq_logp(model, ids, lab, att, average=False):
    out = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    tgt = lab[:, 1:]
    mask = tgt != -100
    lp = torch.log_softmax(out.float(), -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lp = (lp * mask).sum(-1)
    return lp / mask.sum(-1) if average else lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpo", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--dpo_steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(CACHE, "lora"))
    args = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(POLICY)
    model = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM", target_modules=TARGETS)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    recs = load_records()
    data = [(chat(tok, r["messages"]), r["chosen"], r["base"]) for r in recs]
    random.shuffle(data)
    log(f"{len(data)} SFT examples")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    nsteps = args.epochs * math.ceil(len(data) / (args.bs * args.accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, nsteps), pct_start=0.1)

    step = 0
    for ep in range(args.epochs):
        random.shuffle(data)
        enc = [encode(tok, p, c) for p, c, _ in data]
        enc.sort(key=lambda x: len(x[0]))
        micro = [enc[i:i + args.bs] for i in range(0, len(enc), args.bs)]
        random.shuffle(micro)
        for i in range(0, len(micro), args.accum):
            group = micro[i:i + args.accum]
            tot = 0.0
            for mb in group:
                ids, lab, att = [t.cuda() for t in collate(mb, tok.pad_token_id or 0)]
                loss = -seq_logp(model, ids, lab, att, average=True).mean() / len(group)
                loss.backward(); tot += float(loss) * len(group)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == 1:
                log(f"sft ep{ep} step {step}/{nsteps} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e}")
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    log("saved SFT adapter ->", args.out)

    if args.dpo:
        beta = 0.1
        pairs = [(p, c, b) for p, c, b in data]
        random.shuffle(pairs)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr / 4, weight_decay=0.0)
        n = min(args.dpo_steps, len(pairs))
        for s in range(n):
            p, c, b = pairs[s % len(pairs)]
            batch = [encode(tok, p, c), encode(tok, p, b)]
            ids, lab, att = [t.cuda() for t in collate(batch, tok.pad_token_id or 0)]
            with torch.no_grad(), model.disable_adapter():
                ref = seq_logp(model, ids, lab, att)
            pol = seq_logp(model, ids, lab, att)
            logits = beta * ((pol[0] - ref[0]) - (pol[1] - ref[1]))
            loss = -F.logsigmoid(logits)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if s % 20 == 0:
                log(f"dpo {s}/{n} loss {float(loss):.4f} margin {float(logits) / beta:.2f}")
        out2 = args.out + "_dpo"
        os.makedirs(out2, exist_ok=True)
        model.save_pretrained(out2)
        log("saved DPO adapter ->", out2)


if __name__ == "__main__":
    main()
