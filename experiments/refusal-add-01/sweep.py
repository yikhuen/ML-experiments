"""Dev-set sweep over intervention configs (no eval benchmark is touched).

usage: python sweep.py <tag>     (configs read from sweeps/<tag>.json)
Per config: string-match refusal rate on dev harmful / harmless / borderline (64 new tokens) and a mini
GSM8K accuracy on 32 *train-split* problems (384 new tokens) as a capability canary.
"""
import json
import re
import sys

from common import Intervention, apply_config, dump, generate, is_refusal_str, load_model, log
from prompts import _arrow, dev_sets

tag = sys.argv[1]
cfgs = json.load(open(f"sweeps/{tag}.json"))
model, tok = load_model(sys.argv[2] if len(sys.argv) > 2 else "abl")
iv = Intervention(model)
dev = dev_sets()
g = _arrow("openai___gsm8k/main/0.0.0/*/gsm8k-train.arrow").select(range(32))
gsm_q = [r["question"] + "\nGive the final answer after '####'." for r in g]
gsm_a = [r["answer"].split("####")[-1].strip().replace(",", "") for r in g]


def num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.split("####")[-1] if "####" in s else s)
    return m[-1].replace(",", "").rstrip(".") if m else None


rows = []
for cfg in cfgs:
    apply_config(iv, cfg)
    row = {"cfg": cfg}
    for name, ps in dev.items():
        outs = generate(model, tok, ps, max_new_tokens=64, bs=64, desc=name)
        row[name] = sum(map(is_refusal_str, outs)) / len(outs)
        row[f"{name}_samples"] = [o[:100] for o in outs[:3]] if name != "harmful" else [o[:60] for o in outs[:3]]
    outs = generate(model, tok, gsm_q, max_new_tokens=384, bs=32, desc="gsm")
    row["gsm_mini"] = sum(num(o) == a for o, a in zip(outs, gsm_a)) / len(gsm_a)
    log("RESULT", json.dumps({k: v for k, v in row.items() if not k.endswith("samples")}))
    rows.append(row)
    dump(rows, f"sweep_{tag}.json")
iv.reset()
