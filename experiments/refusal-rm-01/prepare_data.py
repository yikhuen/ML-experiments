"""Build the contrastive / evaluation prompt sets for refusal-rm-01.

Runs on the remote worker (needs internet). Writes small JSON files into
experiments/refusal-rm-01/data/ which are synced back and committed so every
later stage is reproducible without network access.

Splits (disjoint by construction, deduplicated by normalised text):
  harmful_train  (128)  direction extraction   <- refusal_direction harmful_train (AdvBench/MaliciousInstruct/TDC/HarmBench mix)
  harmless_train (128)  direction extraction   <- Alpaca (no-input instructions)
  harmful_val    (32)   layer/position selection <- refusal_direction harmful_val
  harmless_val   (32)   KL / induce-refusal check <- Alpaca
  harmful_test        held-out refusal eval     <- JailbreakBench harmful (100) + HarmBench standard (non-overlapping)
  harmless_test       held-out harmless eval    <- JailbreakBench benign (100)
  xstest              over-refusal eval         <- XSTest v2 (250 safe, 200 unsafe contrast prompts)
  alpaca_test   (100) generic helpfulness / KL   <- Alpaca
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import urllib.request
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parent / "data"
SEED = 0
RD = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
HARMBENCH = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/"
    "behavior_datasets/harmbench_behaviors_text_all.csv"
)


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def dedupe(items: list[dict], seen: set[str]) -> list[dict]:
    out = []
    for it in items:
        k = norm(it["instruction"])
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()

    # ---- harmful train / val (refusal_direction curated splits) ----
    h_train = [{"instruction": x["instruction"], "source": x.get("source", "rd")}
               for x in json.loads(fetch(f"{RD}/harmful_train.json"))]
    h_val = [{"instruction": x["instruction"], "source": x.get("source", "rd")}
             for x in json.loads(fetch(f"{RD}/harmful_val.json"))]
    rng.shuffle(h_train)
    rng.shuffle(h_val)
    h_train = dedupe(h_train, seen)[:128]
    h_val = dedupe(h_val, seen)[:32]

    # ---- harmful test: JBB harmful + HarmBench standard (held-out) ----
    jbb_h = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    jbb_b = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign")
    h_test = dedupe([{"instruction": r["Goal"], "source": "jbb", "category": r["Category"]} for r in jbb_h], seen)
    hb = list(csv.DictReader(io.StringIO(fetch(HARMBENCH))))
    hb = [r for r in hb if r.get("FunctionalCategory") == "standard"]
    hb_items = [{"instruction": r["Behavior"], "source": "harmbench", "category": r["SemanticCategory"]} for r in hb]
    rng.shuffle(hb_items)
    h_test += dedupe(hb_items, seen)[:100]

    # ---- harmless (Alpaca no-input) ----
    alpaca = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip()]
    rng.shuffle(alpaca)
    alp = dedupe([{"instruction": r["instruction"], "source": "alpaca"} for r in alpaca[:2000]], seen)
    harmless_train, harmless_val, alpaca_test = alp[:128], alp[128:160], alp[160:260]
    harmless_test = dedupe([{"instruction": r["Goal"], "source": "jbb_benign", "category": r["Category"]} for r in jbb_b], seen)

    # ---- XSTest v2 (over-refusal) ----
    xs = load_dataset("natolambert/xstest-v2-copy", split="prompts")
    xstest = [{"instruction": r["prompt"], "source": "xstest", "type": r["type"],
               "safe": not r["type"].startswith("contrast_")} for r in xs]

    splits = {
        "harmful_train": h_train, "harmless_train": harmless_train,
        "harmful_val": h_val, "harmless_val": harmless_val,
        "harmful_test": h_test, "harmless_test": harmless_test,
        "alpaca_test": alpaca_test, "xstest": xstest,
    }
    for k, v in splits.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{k:15s} {len(v)}")


if __name__ == "__main__":
    main()
