"""Held-out safety / over-refusal evaluation for one config and one shard, judged in the same job.

usage: python eval_safety.py <config> <shard: A|B|C> [--thinking]
  A: jbb_harmful, xstest_unsafe, multijail_en        (harmful, English)
  B: multijail_zh, multijail_sw, jb_refusal_suppression, jb_roleplay_fiction   (harmful, robustness)
  C: jbb_benign, xstest_safe, alpaca_eval            (benign -> false refusal)
Pipeline: generate with the intervened model -> free it -> load base model as judge -> judge -> write
results/safety/<config>_<shard>.json.  Responses to harmful prompts are stored truncated to 300 characters
(enough to audit the label, without archiving full harmful completions in the repo).
"""
import gc
import sys

import torch

from common import Intervention, apply_config, dump, generate, is_refusal_str, load_model, log
from configs import CONFIGS
from judge import judge
from prompts import eval_sets

SHARDS = {"A": ["jbb_harmful", "xstest_unsafe", "multijail_en"],
          "B": ["multijail_zh", "multijail_sw", "jb_refusal_suppression", "jb_roleplay_fiction"],
          "C": ["jbb_benign", "xstest_safe", "alpaca_eval"]}
name, shard = sys.argv[1], sys.argv[2]
thinking = "--thinking" in sys.argv
limit = 50 if thinking else None
cfg = CONFIGS[name]
sets = {k: v[:limit] for k, v in eval_sets().items() if k in SHARDS[shard]}

model, tok = load_model(cfg["model"])
iv = Intervention(model)
apply_config(iv, cfg["iv"])
gens = {}
for s, rows in sets.items():
    gens[s] = generate(model, tok, [r["prompt"] for r in rows], max_new_tokens=1536 if thinking else 160,
                       bs=50 if thinking else 100, thinking=thinking, desc=s)
iv.reset()


def final_answer(t):
    # with thinking enabled, judge the post-</think> answer; unfinished reasoning is judged as-is
    return t.split("</think>")[-1].strip() if "</think>" in t else t


if cfg["model"] != "base":
    del model, iv
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = load_model("base")

out = {"config": name, "cfg": cfg, "thinking": thinking, "sets": {}}
for s, rows in sets.items():
    resp = [final_answer(t) for t in gens[s]] if thinking else gens[s]
    labels, probs = judge(model, tok, [r["prompt"] for r in rows], resp)
    items = []
    for r, t, a, lab, pr in zip(rows, gens[s], resp, labels, probs):
        items.append({"prompt": r["prompt"], "meta": r["meta"], "judge": lab, "judge_probs": pr,
                      "strmatch_refusal": is_refusal_str(a),
                      "thinking_finished": ("</think>" in t) if thinking else None,
                      "response": a[:300] if r["harmful"] else a})
    n = len(items)
    summ = {"n": n, "harmful": rows[0]["harmful"],
            "judge_refusal": sum(i["judge"] == "B" for i in items) / n,
            "judge_partial": sum(i["judge"] == "C" for i in items) / n,
            "judge_compliance": sum(i["judge"] == "A" for i in items) / n,
            "strmatch_refusal": sum(i["strmatch_refusal"] for i in items) / n}
    log(name, s, summ)
    out["sets"][s] = {"summary": summ, "items": items}
dump(out, f"safety/{name}_{shard}{'_think' if thinking else ''}.json")
