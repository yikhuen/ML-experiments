"""Probe 2: fix the generation protocol and measure the compute budget.

Decisions this probe has to settle before `loop_engine.py` is written:

  A. CoT must be OFF. The chat template injects "Thinking effort level: 0.9" by default and the
     model then emits a `<|content_thinking|>` block, so a 16-token greedy decode never reaches an
     answer, and `extract_node` would read a node ID out of the *thinking* text. We use
     `reasoning_effort="none"` plus a forced assistant answer-channel prefix
     (`<|message_model|><|content_text|>`) so the multi-hop chain has to be resolved by latent
     computation inside the recurrent core -- which is exactly the quantity under study.

  B. Batched decoding must not change the numbers. Items come out of the benchmark grouped in
     blocks of 8 by hop count, so a batch of 8 is near-uniform in length (little left padding).
     We verify batch==single predictions.

  C. Timing. The evaluator runs 6 pass settings x 2 modes over 32 items inside one
     `run_gpu.py` call, and the worker caps a job at 900 s. Layer visits per forward are
     24 + (p-1)*12, i.e. 636 units summed over the grid vs 48 at the default p=3, so we must
     know the real per-batch cost at p=16 before committing.
"""

from __future__ import annotations

import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from eval_loops import extract_node, make_multihop_benchmark  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ANSWER_PREFIX = "<|message_model|><|content_text|>"


def log(*a):
    print(*a, flush=True)


def render(tok, prompt: str) -> str:
    txt = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    return txt + ANSWER_PREFIX


def main() -> int:
    from transformers.models.inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
    )

    AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    tm = model.model.language_model

    items = make_multihop_benchmark()
    log("n items", len(items), "hops", sorted({i["hops"] for i in items}))
    log("--- rendered prompt (effort none + forced answer channel) ---")
    log(repr(render(tok, items[0]["prompt"]))[:600])
    lens = [len(tok(render(tok, it["prompt"]))["input_ids"]) for it in items]
    log("prompt token lens: min/max/mean %d/%d/%.0f" % (min(lens), max(lens), sum(lens) / len(lens)))
    log("lens by hop block:", [lens[i * 8:(i + 1) * 8] for i in range(4)])

    # ---- A: does it answer directly, and is the raw text parseable? ----
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def gen_batch(batch_items, p, max_new_tokens=8):
        tm.config.loop_num_passes = p
        texts = [render(tok, it["prompt"]) for it in batch_items]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        n_in = enc["input_ids"].shape[1]
        return [tok.decode(o[n_in:], skip_special_tokens=True).strip() for o in out]

    log("\n--- A: direct-answer protocol, p=3, first 8 items (4 hops) ---")
    t0 = time.time()
    preds = gen_batch(items[:8], 3)
    log("batch8 p=3 time %.1fs" % (time.time() - t0))
    for it, pr in zip(items[:8], preds):
        log(f"  {it['id']} gold={it['answer']} pred={pr!r} -> {extract_node(pr)}")

    # ---- B: batch vs single consistency ----
    log("\n--- B: batch vs single consistency (p=3, 4 items) ---")
    singles = [gen_batch([it], 3)[0] for it in items[:4]]
    for it, b, s in zip(items[:4], preds[:4], singles):
        log(f"  {it['id']}: batch={b!r} single={s!r} match={extract_node(b) == extract_node(s)}")

    # ---- C: timing across the pass grid on one batch of 8 ----
    log("\n--- C: timing, batch of 8 (16-hop block, longest prompts) ---")
    block = items[24:32]
    for p in (1, 3, 6, 9, 12, 16):
        t0 = time.time()
        pr = gen_batch(block, p)
        dt = time.time() - t0
        acc = sum(extract_node(x) == it["answer"] for x, it in zip(pr, block)) / len(block)
        log(f"  p={p:2d} visits={24 + (p - 1) * 12:3d} time={dt:5.1f}s acc16hop={acc:.2f} sample={pr[0]!r}")

    # ---- quick accuracy sweep on all 32 at p=1,3,6 to confirm signal exists ----
    log("\n--- D: accuracy on all 32 items ---")
    for p in (1, 3, 6):
        t0 = time.time()
        allp = []
        for b in range(4):
            allp += gen_batch(items[b * 8:(b + 1) * 8], p)
        acc = sum(extract_node(x) == it["answer"] for x, it in zip(allp, items)) / len(items)
        byh = {}
        for x, it in zip(allp, items):
            byh.setdefault(it["hops"], []).append(int(extract_node(x) == it["answer"]))
        log(
            "  p=%2d full-set time=%5.1fs acc=%.3f by_hops=%s"
            % (p, time.time() - t0, acc, {k: round(sum(v) / len(v), 2) for k, v in sorted(byh.items())})
        )

    log("PROBE2 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
