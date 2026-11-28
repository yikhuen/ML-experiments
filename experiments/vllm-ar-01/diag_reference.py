"""Diagnostic: how stable is the cached HF greedy reference itself?

Regenerates HF outputs for the 8 unique prompts under several numerically-equivalent
configs and scores each against the cached reference with eval_serve's own metric.
Usage: python experiments/vllm-ar-01/diag_reference.py
"""

from __future__ import annotations

import torch
import eval_serve as ev
from transformers import AutoModelForCausalLM, AutoTokenizer

UNIQUE = ev.PROMPTS[:8]


def gen(model, tok, prompts, bs):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=ev.MAX_NEW_TOKENS, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        outs += [tok.decode(r, skip_special_tokens=True) for r in g[:, enc["input_ids"].shape[1]:]]
    return outs


def main() -> None:
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ref = ev.get_reference_outputs()[:8]
    results = {}
    m = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    # Exact reference recipe: bs=16 left-padded over the full 64-prompt list
    full = gen(m, tok, ev.PROMPTS, bs=16)
    results["hf_bf16_padded_bs16 (ref recipe rerun)"] = full[:8]
    results["hf_bf16_padded_bs16 rows 8-15 (same prompts, diff pad slots)"] = full[8:16]
    results["hf_bf16_unpadded_bs1"] = gen(m, tok, UNIQUE, bs=1)
    del m
    torch.cuda.empty_cache()
    m = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, torch_dtype=torch.float32, device_map="cuda").eval()
    results["hf_fp32_unpadded_bs1"] = gen(m, tok, UNIQUE, bs=1)
    for name, outs in results.items():
        print(f"{name:65s} fidelity_vs_cached_ref={ev.token_overlap_fidelity(ref, outs, tok):.4f}")
    fp32 = results["hf_fp32_unpadded_bs1"]
    for name, outs in results.items():
        print(f"{name:65s} fidelity_vs_fp32={ev.token_overlap_fidelity(fp32, outs, tok):.4f}")
    print(f"{'cached_ref':65s} fidelity_vs_fp32={ev.token_overlap_fidelity(fp32, ref, tok):.4f}")


if __name__ == "__main__":
    main()
