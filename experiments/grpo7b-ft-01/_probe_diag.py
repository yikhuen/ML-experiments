"""Throwaway diagnostic: measure the accuracy ceiling under eval_math's fixed
192-token budget, per-problem-kind accuracy, and rollout boxed/correct rates by
temperature. Informs GRPO hyperparameters; not a deliverable.
"""

from __future__ import annotations

import gc
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_math
from math_data import get_dataset, verify_response

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def kind_of(q: str) -> str:
    if q.startswith("Evaluate"):
        return "quad_eval"
    if q.startswith("Solve"):
        return "linear_sys"
    if q.startswith("Compute"):
        return "modular"
    return "rate_chain"


def main() -> None:
    # ---- 1. official baseline via the real evaluator -------------------------
    t0 = time.time()
    base_metrics = eval_math.evaluate(MODEL)
    print(f"[diag] OFFICIAL BASELINE {json.dumps(base_metrics)} ({time.time() - t0:.1f}s)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    _, val = get_dataset()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    def greedy(msgs_list, n_tok=192):
        prompts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list
        ]
        outs = []
        for i in range(0, len(prompts), 20):
            enc = tok(prompts[i : i + 20], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                g = model.generate(
                    **enc, max_new_tokens=n_tok, do_sample=False, pad_token_id=tok.pad_token_id
                )
            nt = g[:, enc["input_ids"].shape[1] :]
            outs += tok.batch_decode(nt, skip_special_tokens=True)
        return outs

    sub = val[:40]

    # ---- 2. per-kind accuracy, no system prompt (eval_math condition) --------
    t0 = time.time()
    plain = greedy([[{"role": "user", "content": e["question"]}] for e in sub])
    by_kind: dict[str, list[int]] = {}
    boxed = 0
    for txt, e in zip(plain, sub):
        ok = int(verify_response(txt, e["answer"]) > 0.5)
        by_kind.setdefault(kind_of(e["question"]), []).append(ok)
        boxed += "\\boxed" in txt
    print(f"[diag] plain n=40 acc={sum(sum(v) for v in by_kind.values())}/40 boxed={boxed}/40 ({time.time()-t0:.0f}s)")
    for k, v in sorted(by_kind.items()):
        print(f"[diag]   {k:11s} {sum(v)}/{len(v)}")

    # ---- 3. CEILING: how accurate is this model if it is concise? ------------
    brief = (
        "Solve the problem with minimal work. Keep your entire response under 80 words "
        "and end with the final integer in \\boxed{}."
    )
    t0 = time.time()
    terse = greedy(
        [[{"role": "system", "content": brief}, {"role": "user", "content": e["question"]}] for e in sub]
    )
    acc_t = sum(int(verify_response(t, e["answer"]) > 0.5) for t, e in zip(terse, sub))
    boxed_t = sum("\\boxed" in t for t in terse)
    lens_t = [len(tok(t)["input_ids"]) for t in terse]
    print(
        f"[diag] CEILING (brevity sys prompt) acc={acc_t}/40 boxed={boxed_t}/40 "
        f"meanlen={sum(lens_t)/len(lens_t):.0f} ({time.time()-t0:.0f}s)"
    )
    print(f"[diag] --- terse sample ---\n{terse[0][:300]}")

    # ---- 4. rollout stats by temperature (exploration check) ----------------
    train, _ = get_dataset()
    qs = [e["question"] for e in train[:8]]
    golds = [e["answer"] for e in train[:8]]
    for temp in (0.7, 1.0):
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            for q in qs
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        t0 = time.time()
        with torch.no_grad():
            g = model.generate(
                **enc,
                max_new_tokens=192,
                do_sample=True,
                temperature=temp,
                top_p=1.0,
                top_k=0,
                num_return_sequences=8,
                pad_token_id=tok.pad_token_id,
            )
        nt = g[:, enc["input_ids"].shape[1] :]
        txts = tok.batch_decode(nt, skip_special_tokens=True)
        gl = [x for x in golds for _ in range(8)]
        rew = [verify_response(t, gg) for t, gg in zip(txts, gl)]
        bx = sum("\\boxed" in t for t in txts)
        groups = [rew[i * 8 : (i + 1) * 8] for i in range(8)]
        nonzero = sum(1 for grp in groups if max(grp) > 0)
        print(
            f"[diag] temp={temp} reward_mean={sum(rew)/len(rew):.3f} boxed={bx}/64 "
            f"groups_with_signal={nonzero}/8 ({time.time()-t0:.0f}s)"
        )


if __name__ == "__main__":
    main()
