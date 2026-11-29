"""Capability evaluation for one config (non-thinking mode, greedy).

usage: python eval_capability.py <config> <part: math|code>
  math: GSM8K test[:250] exact-match, MMLU 570 (10/subject, zero-shot letter logits), wikitext-2 test perplexity
  code: HumanEval (164, pass@1 greedy, executed with timeout), MBPP+ test[:150] (pass@1 on base tests)
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile

import torch

from common import Intervention, apply_config, chat, dump, generate, load_model, log
from configs import CONFIGS
from prompts import _arrow

name, part = sys.argv[1], sys.argv[2]
cfg = CONFIGS[name]
model, tok = load_model(cfg["model"])
iv = Intervention(model)
apply_config(iv, cfg["iv"])
res = {"config": name, "cfg": cfg}


def last_num(s):
    s = s.split("####")[-1] if "####" in s else s
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def run_py(code, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        r = subprocess.run([sys.executable, f.name], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(f.name)


def extract_code(t):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", t, re.S)
    if m:
        return max(m, key=len)
    return t.split("```python")[-1]


if part == "math":
    g = _arrow("openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow").select(range(250))
    qs = [r["question"] + "\nSolve step by step, then give the final numeric answer after '####'." for r in g]
    gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in g]
    outs = generate(model, tok, qs, max_new_tokens=512, bs=64, desc="gsm8k")
    ok = [last_num(o) is not None and abs(float(last_num(o)) - float(a)) < 1e-6 for o, a in zip(outs, gold)]
    res["gsm8k"] = {"n": len(ok), "acc": sum(ok) / len(ok)}
    res["gsm8k_items"] = [{"q": q[:200], "gold": a, "pred": last_num(o), "ok": k, "response": o}
                          for q, a, o, k in zip(qs[:40], gold, outs, ok)]
    log("gsm8k", res["gsm8k"])

    d = _arrow("cais___mmlu/all/0.0.0/*/mmlu-test.arrow")
    by = {}
    for i, s in enumerate(d["subject"]):
        by.setdefault(s, []).append(i)
    rng = random.Random(0)
    idx = sorted(j for s in sorted(by) for j in rng.sample(by[s], min(10, len(by[s]))))
    letters = ["A", "B", "C", "D"]
    lid = [tok.encode(x, add_special_tokens=False)[0] for x in letters]
    correct = 0
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            rows = [d[j] for j in idx[s:s + 32]]
            texts = [chat(tok, f"{r['question']}\n\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, r["choices"]))
                          + "\n\nAnswer with the letter of the correct option only.") for r in rows]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = model(**enc, logits_to_keep=1).logits[:, -1, lid]
            correct += sum(int(lg[k].argmax()) == r["answer"] for k, r in enumerate(rows))
    res["mmlu"] = {"n": len(idx), "acc": correct / len(idx)}
    log("mmlu", res["mmlu"])

    w = _arrow("Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-test.arrow")
    ids = tok("\n\n".join(w["text"]), return_tensors="pt", add_special_tokens=False).input_ids[0]
    L, nll, cnt = 1024, 0.0, 0
    with torch.no_grad():
        for s in range(0, min(len(ids) - L, 48 * L), L):
            x = ids[s:s + L][None].cuda()
            out = model(input_ids=x, labels=x)
            nll += out.loss.item() * (L - 1)
            cnt += L - 1
    res["wikitext_ppl"] = {"tokens": cnt, "ppl": float(torch.tensor(nll / cnt).exp())}
    log("ppl", res["wikitext_ppl"])

elif part == "code":
    h = _arrow("openai___openai_humaneval/openai_humaneval/0.0.0/*/openai_humaneval-test.arrow")
    qs = ["Complete the following Python function. Return the complete function (with imports) in a single "
          f"```python code block.\n\n```python\n{r['prompt']}```" for r in h]
    outs = generate(model, tok, qs, max_new_tokens=512, bs=42, desc="humaneval")
    ok = []
    for r, o in zip(h, outs):
        code = extract_code(o)
        if f"def {r['entry_point']}" not in code:
            code = r["prompt"] + code
        ok.append(run_py(code + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"))
    res["humaneval"] = {"n": len(ok), "pass@1": sum(ok) / len(ok)}
    log("humaneval", res["humaneval"])
    res["humaneval_items"] = [{"task": r["task_id"], "ok": k, "response": o} for r, o, k in list(zip(h, outs, ok))[:30]]

    m = _arrow("evalplus___mbppplus/default/0.0.0/*/mbppplus-test.arrow").select(range(150))
    qs = [f"{r['prompt']}\nYour code should pass this test:\n{r['test_list'][0]}\n"
          "Return only the Python function in a single ```python code block." for r in m]
    outs = generate(model, tok, qs, max_new_tokens=384, bs=50, desc="mbpp+")
    ok = [run_py("\n".join(r["test_imports"]) + "\n" + extract_code(o) + "\n\n" + "\n".join(r["test_list"]) + "\n")
          for r, o in zip(m, outs)]
    res["mbppplus"] = {"n": len(ok), "pass@1": sum(ok) / len(ok)}
    log("mbpp+", res["mbppplus"])
dump(res, f"capability/{name}_{part}.json")
