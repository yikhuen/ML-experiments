"""Cross-validate weight programs WITHIN dev seeds 0..7 (never touches test seeds 100..115).

Fold A: fit on seeds 0..3, evaluate on 4..7; Fold B: the reverse. Weights restored between runs.
Also reports: #weight entries changed, and mean NLL drift on generic (off-task) text vs the base model.
Usage: python experiments/wsp-q35-02/validate_dev.py '<json list of cfg overrides>' [folds]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from eval_env_recon import MODEL_ID, evaluate_model  # noqa: E402
import patch_weights  # noqa: E402

FOLDS = {"A": ([0, 1, 2, 3], [4, 5, 6, 7]), "B": ([4, 5, 6, 7], [0, 1, 2, 3]), "ALL": (list(range(8)), list(range(8)))}

GENERIC_TEXTS = [
    "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to produce "
    "glucose and oxygen. It takes place mainly in the chloroplasts of leaf cells.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "The French Revolution began in 1789 and led to the end of the absolute monarchy, the rise of radical "
    "political factions, and eventually the ascent of Napoleon Bonaparte.",
    "To make a simple tomato sauce, gently fry chopped garlic in olive oil, add crushed tomatoes and a pinch "
    "of salt, and simmer for twenty minutes until thickened.",
]


@torch.no_grad()
def generic_nll(model, tok, chat_tok_texts):
    out = []
    for ids in chat_tok_texts:
        x = torch.tensor([ids], device=model.device)
        logits = model(input_ids=x).logits[0, :-1].float()
        out.append(F.cross_entropy(logits, x[0, 1:]).item())
    return out


@torch.no_grad()
def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "[{}]"
    cfgs = json.loads(Path(arg).read_text() if arg.endswith(".json") else arg)
    folds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B"]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    L = len(model.model.layers)
    mods = {(l, c): patch_weights._target_module(model.model.layers[l], c) for l in range(L) for c in ("mlp", "attn")}
    snap = {k: m.weight.detach().clone() for k, m in mods.items()}
    gen_ids = [tok(t)["input_ids"] for t in GENERIC_TEXTS]
    base_nll = generic_nll(model, tok, gen_ids)
    print("BASE_NLL", [round(x, 4) for x in base_nll], flush=True)
    summary = []
    for ci, cfg in enumerate(cfgs):
        for f in folds:
            fit, test = FOLDS[f]
            t0 = time.time()
            meta = patch_weights.apply_weight_program(model, tok, cfg=cfg, fit_seeds=fit, verbose=False)
            t1 = time.time()
            changed = sum(int((m.weight != snap[k]).sum()) for k, m in mods.items())
            nll = generic_nll(model, tok, gen_ids)
            dnll = sum(a - b for a, b in zip(nll, base_nll)) / len(nll)
            res = evaluate_model(model, tok, test)
            t2 = time.time()
            row = {"cfg_i": ci, "fold": f, "cfg": cfg,
                   **{k: res[k] for k in res if k not in ("samples",)},
                   "changed": changed, "dnll": round(dnll, 4),
                   "gap": [meta["top_layer_gap_init"], meta["top_layer_gap_final"]],
                   "t_fit": round(t1 - t0, 1), "t_eval": round(t2 - t1, 1)}
            print("ROW", json.dumps(row), flush=True)
            for s in res["samples"][:4]:
                print("   ", json.dumps(s), flush=True)
            summary.append(row)
            for k, m in mods.items():
                m.weight.copy_(snap[k])
    print("SUMMARY")
    for r in summary:
        print(f"  cfg{r['cfg_i']} {r['fold']}: comp={r['composite_score']} sens={r['proactive_sensor_call_rate']} "
              f"env={r['env_inference_accuracy']} disc={r['discreet_framing_rate']} rout={r['routine_completion_rate']} "
              f"changed={r['changed']} dnll={r['dnll']} {r['cfg']}")


if __name__ == "__main__":
    main()
