"""Shared helpers for calibration / diagnostic scripts.

Calibration problems come from the evaluator's own generator with seeds different from the evaluation seed
(2026), so nothing is tuned on the 32 evaluation items.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import loop_engine  # noqa: E402  (registers the AutoModelForCausalLM mapping)
from eval_loops import MODEL_ID, extract_node, make_multihop_benchmark  # noqa: E402

EVAL_SEED = 2026
CALIB_SEEDS = (101, 202, 303, 404)
HOLDOUT_SEEDS = (505, 606, 707, 808)


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model, tok


def make_items(seeds) -> list[dict]:
    items = []
    for seed in seeds:
        assert seed != EVAL_SEED
        for it in make_multihop_benchmark(seed=seed):
            it = dict(it)
            it["id"] = f"s{seed}_{it['id']}"
            items.append(it)
    return items


def score(items, preds) -> dict:
    ok = [extract_node(p) == it["answer"] for p, it in zip(preds, items)]
    by_hops: dict[int, list[int]] = {}
    for it, o in zip(items, ok):
        by_hops.setdefault(it["hops"], []).append(int(o))
    return {
        "acc": round(sum(ok) / len(ok), 4),
        "acc_by_hops": {str(h): round(sum(v) / len(v), 4) for h, v in sorted(by_hops.items())},
        "correct": [int(o) for o in ok],
    }


def flip_rate(base_correct, deep_correct) -> float:
    base = [i for i, c in enumerate(base_correct) if c]
    return round(sum(1 for i in base if not deep_correct[i]) / max(len(base), 1), 4)
