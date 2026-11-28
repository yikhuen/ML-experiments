"""Throwaway timing probe: model load, greedy eval batch, and sampled-generation cost.

Used only to budget the single-job GRPO run; not part of the experiment deliverables.
"""

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from math_data import get_dataset, verify_response

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def main() -> None:
    t0 = time.time()
    train, val = get_dataset()
    print(f"[probe] dataset: n_train={len(train)} n_val={len(val)} ({time.time() - t0:.1f}s)")
    print(f"[probe] sample train q: {train[0]['question'][:110]}")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"[probe] tokenizer loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    load_s = time.time() - t0
    print(f"[probe] MODEL LOAD: {load_s:.1f}s")
    print(f"[probe] gpu mem alloc: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    # --- greedy eval cost: one batch of 20, exactly like eval_math.py ---
    batch = val[:20]
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": ex["question"]}], tokenize=False, add_generation_prompt=True
        )
        for ex in batch
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id)
    greedy_s = time.time() - t0
    new_toks = gen[:, enc["input_ids"].shape[1] :]
    texts = tok.batch_decode(new_toks, skip_special_tokens=True)
    corr = sum(int(verify_response(t, ex["answer"]) > 0.5) for t, ex in zip(texts, batch))
    gen_lens = [int((r != tok.pad_token_id).sum()) for r in new_toks]
    print(f"[probe] GREEDY batch20 x192tok: {greedy_s:.1f}s -> est 5 batches = {greedy_s * 5:.0f}s")
    print(f"[probe] batch acc {corr}/20; mean gen len {sum(gen_lens) / len(gen_lens):.0f} tok")
    print(f"[probe] --- sample completion ---\n{texts[0][:400]}")

    # --- GRPO-style sampled rollout cost: 8 generations x 8 prompts = 64 seqs ---
    gprompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": ex["question"]}], tokenize=False, add_generation_prompt=True
        )
        for ex in train[:8]
    ]
    enc2 = tok(gprompts, return_tensors="pt", padding=True).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        g2 = model.generate(
            **enc2,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.9,
            top_p=1.0,
            num_return_sequences=8,
            pad_token_id=tok.pad_token_id,
        )
    roll_s = time.time() - t0
    nt2 = g2[:, enc2["input_ids"].shape[1] :]
    lens2 = [int((r != tok.pad_token_id).sum()) for r in nt2]
    print(f"[probe] ROLLOUT 8 prompts x 8 samples x<=256tok: {roll_s:.1f}s (mean len {sum(lens2) / len(lens2):.0f})")
    print(f"[probe] total probe wall: {time.time() - t0:.1f}s for rollout stage")


if __name__ == "__main__":
    main()
