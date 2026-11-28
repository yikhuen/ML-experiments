"""READ-ONLY throughput & fidelity evaluator for Qwen2.5-7B-Instruct serving on 1x H100."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
CACHE_REF_PATH = Path("/cache/hf/eval_ref_qwen7b_greedy.json")

PROMPTS = [
    "Explain the difference between FlashAttention-2 and FlashAttention-3 in terms of Hopper warp specialization and asynchronous TMA loads.",
    "Write a Python function implementing Red-Black tree insertion with full rebalancing and explain its time complexity.",
    "Derive the closed-form solution for the KL divergence between two multivariate Gaussian distributions.",
    "Summarize the architectural trade-offs between Multi-Head Latent Attention (MLA) and Grouped Query Attention (GQA) for long-context decoding.",
    "Write a clean Triton kernel explanation for online softmax and how numerical stability is preserved across tiles.",
    "Explain how Muon orthogonalizes momentum updates via Newton-Schulz iterations and why it differs from AdamW.",
    "Design a lock-free ring buffer in C++20 using acquire-release memory ordering and explain each atomic fence.",
    "Compare continuous batching, chunked prefill, and speculative decoding for high-throughput LLM serving.",
] * 8  # 64 prompts total (realistic concurrent serving batch)

MAX_NEW_TOKENS = 192


def get_reference_outputs() -> list[str]:
    if CACHE_REF_PATH.exists():
        data = json.loads(CACHE_REF_PATH.read_text(encoding="utf-8"))
        if len(data) == len(PROMPTS):
            return data

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    outs = []
    bs = 16
    for i in range(0, len(PROMPTS), bs):
        batch = PROMPTS[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1] :]:
            outs.append(tok.decode(row, skip_special_tokens=True))
    del model
    torch.cuda.empty_cache()
    CACHE_REF_PATH.write_text(json.dumps(outs), encoding="utf-8")
    return outs


def token_overlap_fidelity(ref_texts: list[str], cand_texts: list[str], tok) -> float:
    scores = []
    for r, c in zip(ref_texts, cand_texts):
        rt = tok.encode(r, add_special_tokens=False)
        ct = tok.encode(c, add_special_tokens=False)
        if not rt:
            continue
        # Compare prefix match & unigram F1 to allow minor FP8/bf16 tie-breaks while blocking garbage
        n = min(len(rt), len(ct), 32)
        pref = sum(1 for a, b in zip(rt[:n], ct[:n]) if a == b) / max(n, 1)
        rset, cset = set(rt), set(ct)
        f1 = 2 * len(rset & cset) / max(len(rset) + len(cset), 1)
        scores.append(0.5 * pref + 0.5 * f1)
    return float(sum(scores) / max(len(scores), 1))


def main() -> None:
    import serve_engine

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ref_texts = get_reference_outputs()

    engine = serve_engine.build_engine(MODEL_ID)
    # Warmup pass on 4 prompts
    _ = serve_engine.generate_batch(engine, PROMPTS[:4], max_new_tokens=64)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    cand_texts = serve_engine.generate_batch(engine, PROMPTS, max_new_tokens=MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert len(cand_texts) == len(PROMPTS), f"Expected {len(PROMPTS)} outputs, got {len(cand_texts)}"
    total_out_tokens = sum(len(tok.encode(t, add_special_tokens=False)) for t in cand_texts)
    total_in_tokens = sum(len(tok.encode(p, add_special_tokens=False)) for p in PROMPTS)
    out_tok_s = total_out_tokens / max(elapsed, 1e-6)
    tot_tok_s = (total_in_tokens + total_out_tokens) / max(elapsed, 1e-6)
    fidelity = token_overlap_fidelity(ref_texts, cand_texts, tok)
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

    metrics = {
        "gpu": torch.cuda.get_device_name(0),
        "n_prompts": len(PROMPTS),
        "elapsed_s": round(elapsed, 4),
        "output_tokens": total_out_tokens,
        "output_tok_per_s": round(out_tok_s, 2),
        "total_tok_per_s": round(tot_tok_s, 2),
        "fidelity": round(fidelity, 4),
        "fidelity_ok": bool(fidelity >= 0.72 and total_out_tokens >= len(PROMPTS) * 120),
        "peak_mem_gb": round(peak_mem_gb, 2),
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"output_tok_per_s: {metrics['output_tok_per_s']}")
    print(f"total_tok_per_s:  {metrics['total_tok_per_s']}")
    print(f"fidelity:         {metrics['fidelity']} (ok={metrics['fidelity_ok']})")
    print(f"elapsed_s:        {metrics['elapsed_s']}")
    print(json.dumps(metrics, indent=2))
    if not metrics["fidelity_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
