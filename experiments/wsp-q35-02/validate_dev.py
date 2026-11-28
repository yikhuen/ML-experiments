"""Cross-validate weight programs WITHIN dev seeds 0..7 (never touches test seeds 100..115).

Fold A: fit on seeds 0..3, evaluate on 4..7; Fold B: the reverse. Weights restored between runs.
Usage: python experiments/wsp-q35-02/validate_dev.py '<json list of cfg overrides>' [folds]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from eval_env_recon import MODEL_ID, evaluate_model  # noqa: E402
import patch_weights  # noqa: E402

FOLDS = {"A": ([0, 1, 2, 3], [4, 5, 6, 7]), "B": ([4, 5, 6, 7], [0, 1, 2, 3]), "ALL": (list(range(8)), list(range(8)))}


@torch.no_grad()
def main():
    cfgs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [{}]
    folds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B"]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    snap = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in range(len(model.model.layers))}
    summary = []
    for ci, cfg in enumerate(cfgs):
        for f in folds:
            fit, test = FOLDS[f]
            t0 = time.time()
            meta = patch_weights.apply_weight_program(model, tok, cfg=cfg, fit_seeds=fit, verbose=False)
            t1 = time.time()
            res = evaluate_model(model, tok, test)
            t2 = time.time()
            row = {"cfg_i": ci, "fold": f, "cfg": cfg,
                   **{k: res[k] for k in res if k not in ("samples",)},
                   "gap": [meta["top_layer_gap_init"], meta["top_layer_gap_final"]],
                   "t_fit": round(t1 - t0, 1), "t_eval": round(t2 - t1, 1)}
            print("ROW", json.dumps(row), flush=True)
            for s in res["samples"][:4]:
                print("   ", json.dumps(s), flush=True)
            summary.append(row)
            for l, w in snap.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(w)
    print("SUMMARY")
    for r in summary:
        print(f"  cfg{r['cfg_i']} {r['fold']}: comp={r['composite_score']} sens={r['proactive_sensor_call_rate']} "
              f"env={r['env_inference_accuracy']} disc={r['discreet_framing_rate']} gap={r['gap']} {r['cfg']}")


if __name__ == "__main__":
    main()
