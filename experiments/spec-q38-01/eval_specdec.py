"""READ-ONLY throughput & fidelity evaluator for Qwen/Qwen3.8-27B speculative decoding on 1x H100.

DO NOT MODIFY THIS FILE.
Evaluates candidate `spec_engine.py` against a cached greedy BF16 reference on 24 distinct
reasoning, math, and coding prompts, reporting output_tok_per_s, prefix/unigram fidelity,
exact-answer consistency, and output diversity.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID = "Qwen/Qwen3.8-27B"
CACHE_REF_PATH = Path("/cache/hf/eval_ref_qwen38_27b_greedy_v2.json")
MAX_NEW_TOKENS = 256

# 24 distinct prompts (8 exact-answer math/code checks + 16 diverse coding/systems/reasoning prompts)
PROMPTS: list[str] = [
    # 0..7: deterministic exact-answer checks (concise so they always finish well within 256 tokens)
    "Compute (17 * 23 + 19^2) mod 13. Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "How many distinct permutations of the word MISSISSIPPI exist? Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "Let a_0 = 1, a_1 = 2, and a_n = 2*a_{n-1} + a_{n-2}. Compute a_6. Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "What is the sum of all positive divisors of 360? Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "In Python, what is the exact integer value of sum(i*i for i in range(1, 16) if i % 2 == 1)? Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "How many edges does a complete bipartite graph K_{7, 11} have? Be concise (max 2 short lines, no LaTeX) and end with FINAL: <int>.",
    "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    "What is the 10th Fibonacci number F_10 where F_1=1, F_2=1, F_3=2? Be concise (max 3 short lines, no LaTeX) and end with FINAL: <int>.",
    # 8..23: diverse coding, algorithms, and systems prompts
    "Write a concise Python function implementing iterative binary search that returns the leftmost index where target >= arr[i], with edge-case handling.",
    "Implement a Python LRU cache class with O(1) get and put using OrderedDict or a doubly linked list, and explain the eviction invariant.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq for an adjacency list graph and state its time complexity.",
    "Explain how speculative decoding preserves the exact target model probability distribution using rejection sampling and residual resampling.",
    "Write a clean Python function to detect whether a directed graph contains a cycle using three-color DFS and return one cycle if found.",
    "Derive the closed-form KL divergence D_KL(N(mu1, sigma1^2) || N(mu2, sigma2^2)) between two univariate Gaussian distributions.",
    "Implement an interval-merging algorithm in Python that merges overlapping half-open intervals [start, end) and handles unsorted input.",
    "Compare FlashAttention-2 and FlashAttention-3 in terms of warp specialization, WGMMA utilization, and asynchronous TMA memory copies on Hopper.",
    "Write a Python trie (prefix tree) supporting insert, exact search, and count_with_prefix in O(L) time per operation.",
    "Explain the memory-bandwidth bottleneck in autoregressive LLM decoding and why multi-token prediction (MTP) heads improve arithmetic intensity.",
    "Write a Python function computing the longest increasing subsequence (LIS) length in O(n log n) using patience sorting and bisect.",
    "Implement a thread-safe bounded producer-consumer ring buffer sketch in Python using threading.Condition and explain why while-loops are needed.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative position shifts in attention dot products via 2D rotation matrices.",
    "Write a Python function solving the 0/1 knapsack problem with O(W) space and show how to reconstruct one optimal item subset if needed.",
    "Compare grouped-query attention (GQA), multi-query attention (MQA), and multi-head latent attention (MLA) in KV-cache bytes per token.",
    "Write a Python implementation of Kahn's topological sort algorithm that detects cycles and returns a lexicographically smallest valid ordering.",
]

EXACT_ANSWERS: dict[int, str] = {
    0: "11",     # (391 + 361) = 752; 752 = 57*13 + 11
    1: "34650",  # 11! / (4! 4! 2!)
    2: "169",    # 1, 2, 5, 12, 29, 70, 169
    3: "1170",   # 360 = 2^3 * 3^2 * 5 => 15 * 13 * 6 = 1170
    4: "680",    # 1+9+25+49+81+121+169+225 = 680
    5: "77",     # 7 * 11
    6: "23",     # 23 mod 3=2, mod 5=3, mod 7=2
    7: "55",     # F_10 = 55
}


def format_prompts(tok) -> list[str]:
    formatted = []
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        try:
            s = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(s)
    return formatted


def get_reference_outputs(formatted_prompts: list[str]) -> list[str]:
    if CACHE_REF_PATH.exists():
        try:
            data = json.loads(CACHE_REF_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) == len(formatted_prompts):
                return data
        except Exception:
            pass

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        language_model_only=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    outs = llm.generate(formatted_prompts, sp, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    CACHE_REF_PATH.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return texts


def compute_fidelity(ref_texts: list[str], cand_texts: list[str], tok) -> dict:
    pref32_list, pref64_list, f1_list, composite_list = [], [], [], []
    for r, c in zip(ref_texts, cand_texts):
        rt = tok.encode(r, add_special_tokens=False)
        ct = tok.encode(c, add_special_tokens=False)
        if not rt:
            continue
        n32 = min(len(rt), len(ct), 32)
        p32 = sum(1 for a, b in zip(rt[:n32], ct[:n32]) if a == b) / max(n32, 1)
        n64 = min(len(rt), len(ct), 64)
        p64 = sum(1 for a, b in zip(rt[:n64], ct[:n64]) if a == b) / max(n64, 1)
        rset, cset = set(rt), set(ct)
        f1 = 2 * len(rset & cset) / max(len(rset) + len(cset), 1)
        pref32_list.append(p32)
        pref64_list.append(p64)
        f1_list.append(f1)
        composite_list.append(0.5 * p32 + 0.5 * f1)

    ans_ok = 0
    ref_ans_ok = 0
    ans_details = {}
    for idx, gold in EXACT_ANSWERS.items():
        def _extract(txt: str) -> str:
            m = re.search(r"FINAL\s*:\s*\*?\*?(-?[\d,]+)", txt)
            if m:
                return m.group(1).replace(",", "")
            nums = re.findall(r"-?\d+", txt.replace(",", ""))
            return nums[-1] if nums else ""

        got = _extract(cand_texts[idx])
        ref_got = _extract(ref_texts[idx])
        ok = got == gold
        r_ok = ref_got == gold
        ans_ok += int(ok)
        ref_ans_ok += int(r_ok)
        ans_details[str(idx)] = {"gold": gold, "got": got, "ref_got": ref_got, "ok": ok}

    return {
        "exact_prefix_32": round(sum(pref32_list) / max(len(pref32_list), 1), 4),
        "exact_prefix_64": round(sum(pref64_list) / max(len(pref64_list), 1), 4),
        "unigram_f1": round(sum(f1_list) / max(len(f1_list), 1), 4),
        "fidelity": round(sum(composite_list) / max(len(composite_list), 1), 4),
        "exact_answer_acc": round(ans_ok / len(EXACT_ANSWERS), 4),
        "ref_exact_answer_acc": round(ref_ans_ok / len(EXACT_ANSWERS), 4),
        "exact_answer_details": ans_details,
    }


def main() -> None:
    import spec_engine

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    formatted = format_prompts(tok)
    ref_texts = get_reference_outputs(formatted)

    t_load0 = time.perf_counter()
    engine = spec_engine.build_engine(MODEL_ID)
    load_s = time.perf_counter() - t_load0

    # Warmup pass on 4 prompts
    _ = spec_engine.generate_batch(engine, formatted[:4], max_new_tokens=48)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    cand_texts = spec_engine.generate_batch(engine, formatted, max_new_tokens=MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert len(cand_texts) == len(formatted), f"Expected {len(formatted)} outputs, got {len(cand_texts)}"
    tok_lens = [len(tok.encode(t, add_special_tokens=False)) for t in cand_texts]
    total_out_tokens = sum(tok_lens)
    total_in_tokens = sum(len(tok.encode(p, add_special_tokens=False)) for p in formatted)
    out_tok_s = total_out_tokens / max(elapsed, 1e-6)
    tot_tok_s = (total_in_tokens + total_out_tokens) / max(elapsed, 1e-6)

    fid = compute_fidelity(ref_texts, cand_texts, tok)
    unique_ratio = len(set(t.strip() for t in cand_texts)) / max(len(cand_texts), 1)
    min_tok = min(tok_lens) if tok_lens else 0

    fidelity_ok = bool(
        fid["fidelity"] >= 0.80
        and fid["exact_prefix_32"] >= 0.70
        and fid["exact_answer_acc"] >= max(0.0, fid["ref_exact_answer_acc"] - 0.126)
        and unique_ratio >= 0.95
        and total_out_tokens >= len(formatted) * 70
    )

    metrics = {
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "n_prompts": len(formatted),
        "load_s": round(load_s, 2),
        "elapsed_s": round(elapsed, 4),
        "output_tokens": total_out_tokens,
        "min_output_tokens": min_tok,
        "mean_output_tokens": round(total_out_tokens / max(len(formatted), 1), 2),
        "unique_output_ratio": round(unique_ratio, 4),
        "output_tok_per_s": round(out_tok_s, 2),
        "total_tok_per_s": round(tot_tok_s, 2),
        **fid,
        "fidelity_ok": fidelity_ok,
        "sample_outputs": [t[:240] for t in cand_texts[:4]],
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"output_tok_per_s:  {metrics['output_tok_per_s']}")
    print(f"total_tok_per_s:   {metrics['total_tok_per_s']}")
    print(f"fidelity:          {metrics['fidelity']} (pref32={metrics['exact_prefix_32']}, f1={metrics['unigram_f1']})")
    print(f"exact_answer_acc:  {metrics['exact_answer_acc']}")
    print(f"fidelity_ok:       {metrics['fidelity_ok']}")
    print(f"elapsed_s:         {metrics['elapsed_s']}")
    if not fidelity_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
