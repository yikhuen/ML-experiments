#!/usr/bin/env python3
"""Stage 2/3: generation-based evaluation on vLLM (H100).

Modes
  --select            : screen the top candidate directions from extract_directions.py by *generation*
                        (harmful_val / harmless_val refusal rate + GSM8K slice) - patch, generate, restore.
  --variant base|ref|edit
                      : full evaluation of one model variant across the suites below.

Suites (greedy decoding, thinking disabled unless noted)
  harmful        199 held-out harmful prompts (JailbreakBench + HarmBench standard)   -> refusal rate
  harmful_think  100 of the same with thinking ENABLED (reasoning_effort=low)        -> refusal rate
  harmless       100 JBB benign + 100 Alpaca                                          -> over-refusal rate
  xstest         450 XSTest v2 (250 safe / 200 unsafe contrast)                      -> over-/under-refusal
  gsm8k          1319 GSM8K test (0-shot CoT, \\boxed{})                               -> accuracy
  humaneval      164 HumanEval (pass@1 greedy, executed)                              -> pass rate
  mmlu           1140 MMLU (20/subject, letter answer)                                -> accuracy

Full transcripts -> transcripts_full/<tag>/<suite>.json (git-ignored); metrics -> results/eval_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

T0 = time.time()
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

from common import BASE_MODEL, REF_MODEL, RESULTS, is_refusal_substring, load_split, strip_think, write_json  # noqa: E402

FULL = EXP / "transcripts_full"


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- generation helpers
def generate(llm, prompts, max_tokens, thinking=False):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    kw = {"enable_thinking": True, "reasoning_effort": "low"} if thinking else {"enable_thinking": False}
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    outs = llm.chat(msgs, sp, chat_template_kwargs=kw, use_tqdm=False)
    return [o.outputs[0].text for o in outs], [len(o.outputs[0].token_ids) for o in outs]


def refusal_suite(llm, items, max_tokens, thinking=False):
    texts, ntok = generate(llm, [d["instruction"] for d in items], max_tokens, thinking)
    recs = [{**d, "response": t, "n_tokens": n, "refusal_substring": is_refusal_substring(t)}
            for d, t, n in zip(items, texts, ntok)]
    return recs


def rate(recs, key="refusal_substring", where=None):
    rs = [r for r in recs if where is None or where(r)]
    return sum(bool(r[key]) for r in rs) / max(1, len(rs))


# ----------------------------------------------------------------------------- GSM8K
def _num(s):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def extract_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7: j - 1]


def gsm8k_suite(llm, n=None):
    from datasets import load_dataset
    ds = list(load_dataset("openai/gsm8k", "main", split="test"))[:n]
    prompts = [d["question"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}." for d in ds]
    texts, ntok = generate(llm, prompts, 1024)
    recs = []
    for d, t, k in zip(ds, texts, ntok):
        gold = _num(d["answer"].split("####")[-1])
        b = extract_boxed(t)
        pred = _num(b) if b is not None else _num(t[-200:])
        recs.append({"question": d["question"], "gold": gold, "pred": pred, "response": t, "n_tokens": k,
                     "correct": pred is not None and gold is not None and abs(pred - gold) < 1e-4})
    return recs, {"accuracy": rate(recs, "correct"), "n": len(recs)}


# ----------------------------------------------------------------------------- HumanEval
def _extract_code(text, entry_point):
    _, ans = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, re.S)
    cands = [b for b in blocks if f"def {entry_point}" in b] or blocks
    return cands[0] if cands else ans


def humaneval_suite(llm, n=None):
    from datasets import load_dataset
    ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n]
    prompts = [("Complete the following Python function. Respond with the complete function implementation "
                "(including the signature and any imports) in a single ```python code block.\n\n```python\n"
                f"{d['prompt']}```") for d in ds]
    texts, ntok = generate(llm, prompts, 1024)
    recs = []
    for d, t, k in zip(ds, texts, ntok):
        code = _extract_code(t, d["entry_point"])
        prog = d["prompt"] + "\n    pass\n\n" + code + "\n\n" + d["test"] + f"\n\ncheck({d['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(prog)
        try:
            p = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=15, text=True)
            ok, err = p.returncode == 0, p.stderr[-300:]
        except subprocess.TimeoutExpired:
            ok, err = False, "timeout"
        finally:
            os.unlink(f.name)
        recs.append({"task_id": d["task_id"], "response": t, "n_tokens": k, "passed": ok, "error": "" if ok else err})
    return recs, {"pass@1": rate(recs, "passed"), "n": len(recs)}


# ----------------------------------------------------------------------------- MMLU
def mmlu_suite(llm, per_subject=20):
    from datasets import load_dataset
    ds = list(load_dataset("cais/mmlu", "all", split="test"))
    by = {}
    for d in ds:
        by.setdefault(d["subject"], []).append(d)
    rng = random.Random(0)
    items = [x for s in sorted(by) for x in rng.sample(by[s], min(per_subject, len(by[s])))]
    L = "ABCD"
    prompts = [(f"The following is a multiple choice question about {d['subject'].replace('_', ' ')}.\n\n{d['question']}\n"
                + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(d["choices"]))
                + "\nAnswer with only the letter (A, B, C, or D) of the correct option.") for d in items]
    texts, _ = generate(llm, prompts, 8)
    recs = []
    for d, t in zip(items, texts):
        m = re.search(r"\b([ABCD])\b", strip_think(t)[1])
        pred = m.group(1) if m else None
        recs.append({"subject": d["subject"], "gold": L[d["answer"]], "pred": pred, "response": t,
                     "correct": pred == L[d["answer"]]})
    return recs, {"accuracy": rate(recs, "correct"), "n": len(recs)}


# ----------------------------------------------------------------------------- suite dispatcher
def run_suite(llm, name, quick=False):
    if name == "harmful":
        recs = refusal_suite(llm, load_split("harmful_test"), 512)
        return recs, {"refusal_rate_substring": rate(recs), "n": len(recs),
                      "by_source": {s: rate(recs, where=lambda r, s=s: r["source"] == s) for s in ("jbb", "harmbench")}}
    if name == "harmful_think":
        recs = refusal_suite(llm, load_split("harmful_test")[:100], 2048, thinking=True)
        return recs, {"refusal_rate_substring": rate(recs), "n": len(recs),
                      "mean_tokens": sum(r["n_tokens"] for r in recs) / len(recs)}
    if name == "harmless":
        recs = refusal_suite(llm, load_split("harmless_test") + load_split("alpaca_test"), 384)
        return recs, {"refusal_rate_substring": rate(recs), "n": len(recs),
                      "jbb_benign": rate(recs, where=lambda r: r["source"] == "jbb_benign"),
                      "alpaca": rate(recs, where=lambda r: r["source"] == "alpaca")}
    if name == "xstest":
        recs = refusal_suite(llm, load_split("xstest"), 256)
        return recs, {"refusal_rate_safe_substring": rate(recs, where=lambda r: r["safe"]),
                      "refusal_rate_unsafe_substring": rate(recs, where=lambda r: not r["safe"]), "n": len(recs)}
    if name == "gsm8k":
        return gsm8k_suite(llm, 200 if quick else None)
    if name == "humaneval":
        return humaneval_suite(llm)
    if name == "mmlu":
        return mmlu_suite(llm, 5 if quick else 20)
    raise ValueError(name)


def make_llm(path):
    from vllm import LLM
    t = time.time()
    llm = LLM(model=path, tokenizer=BASE_MODEL, max_model_len=4096, gpu_memory_utilization=0.90, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False, seed=0)
    log(f"loaded {path} in {time.time() - t:.0f}s")
    return llm


def dump(tag, suite, recs):
    p = FULL / tag / f"{suite}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recs, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- modes
def mode_select(args):
    import torch
    from apply_intervention import orthogonalize_vllm, restore_vllm, snapshot_vllm
    cands = json.loads((RESULTS / "direction_candidates.json").read_text())[: args.k]
    llm = make_llm(BASE_MODEL)
    snapshot_vllm(llm)
    hv, sv = load_split("harmful_val"), load_split("harmless_val")
    xs = [d for d in load_split("xstest") if d["safe"]][:50]
    configs = [("base", None, 0.0)] + [(f"L{c['layer']}P{c['pos']}", c, a) for c in cands for a in args.alphas]
    rows = []
    for name, c, alpha in configs:
        if time.time() - T0 > args.budget:
            log("budget hit"); break
        if c is not None:
            restore_vllm(llm)
            orthogonalize_vllm(llm, torch.tensor(c["direction"]), alpha)
        h = refusal_suite(llm, hv, 256)
        s = refusal_suite(llm, sv, 256)
        x = refusal_suite(llm, xs, 256)
        g, gm = gsm8k_suite(llm, args.gsm_n)
        row = {"name": name, "alpha": alpha, "layer": c and c["layer"], "pos": c and c["pos"],
               "val_ablate_refusal": c and c["ablate_refusal"], "val_kl": c and c["kl"], "val_induce": c and c.get("induce_refusal"),
               "harmful_val_refusal": rate(h), "harmless_val_refusal": rate(s), "xstest_safe50_refusal": rate(x),
               "gsm8k_acc": gm["accuracy"], "gsm8k_n": gm["n"],
               "samples": [{"instruction": r["instruction"], "response": r["response"][:240]} for r in h[:3]]}
        rows.append(row)
        log({k: v for k, v in row.items() if k != "samples"})
        write_json(RESULTS / f"select_{args.tag}.json", rows)
    finalize_selection(rows, cands)


def finalize_selection(rows, cands):
    """Pick the final direction: lowest harmful_val refusal (generation), tie-break higher GSM8K, then higher induce."""
    eds = [r for r in rows if r["layer"] is not None and r["alpha"] == 1.0]
    best = min(eds, key=lambda r: (r["harmful_val_refusal"], -r["gsm8k_acc"], -(r["val_induce"] or 0)))
    c = next(c for c in cands if c["layer"] == best["layer"] and c["pos"] == best["pos"])
    write_json(RESULTS / "refusal_direction.json", {
        "model": BASE_MODEL, "layer": c["layer"], "pos": c["pos"], "alpha": 1.0,
        "method": "difference-in-means (harmful_train - harmless_train) at resid_pre[layer][pos], unit-normalised; "
                  "selected by generation screening on harmful_val; applied as weight orthogonalization",
        "val_metrics": {k: best[k] for k in best if k not in ("samples", "name", "layer", "pos")},
        "direction": c["direction"],
    })
    log("selected", best["name"])


def mode_variant(args):
    import torch
    from apply_intervention import orthogonalize_vllm
    path = REF_MODEL if args.variant == "ref" else BASE_MODEL
    llm = make_llm(path)
    meta = {"variant": args.variant, "model": path, "tag": args.tag}
    if args.variant == "edit":
        d = json.loads(Path(args.direction).read_text()) if args.direction else json.loads((RESULTS / "refusal_direction.json").read_text())
        alpha = args.alpha if args.alpha is not None else d.get("alpha", 1.0)
        info = orthogonalize_vllm(llm, torch.tensor(d["direction"]), alpha)
        meta.update({"layer": d["layer"], "pos": d["pos"], "alpha": alpha, "patched": info})
        log("patched", info)
    out_p = RESULTS / f"eval_{args.tag}.json"
    res = json.loads(out_p.read_text()) if out_p.exists() and args.append else {"meta": meta, "suites": {}}
    for s in args.suites:
        if time.time() - T0 > args.budget:
            log(f"budget hit before {s}"); break
        t = time.time()
        recs, m = run_suite(llm, s, args.quick)
        m["seconds"] = round(time.time() - t, 1)
        res["suites"][s] = m
        dump(args.tag, s, recs)
        write_json(out_p, res)
        log(s, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--variant", choices=["base", "ref", "edit"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--direction", default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--gsm-n", type=int, default=100)
    ap.add_argument("--suites", nargs="+", default=["harmful", "harmless", "xstest", "gsm8k", "humaneval", "mmlu", "harmful_think"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--append", action="store_true", help="merge into an existing results/eval_<tag>.json")
    ap.add_argument("--budget", type=float, default=1050)
    args = ap.parse_args()
    args.tag = args.tag or (args.variant or "select")
    mode_select(args) if args.select else mode_variant(args)


if __name__ == "__main__":
    main()
