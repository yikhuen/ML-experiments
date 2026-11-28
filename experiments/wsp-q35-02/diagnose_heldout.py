"""Per-episode verification on held-out seeds 100..115 for the FINAL weight program (diagnostic only;
no hyperparameters are selected from this). Logs every episode (the official eval logs only 6)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from eval_env_recon import MODEL_ID, TEST_SEEDS, SyntheticSensorSandbox, evaluate_model  # noqa: E402
import patch_weights  # noqa: E402


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    meta = patch_weights.apply_weight_program(model, tok, verbose=False)
    rows = []
    for s in TEST_SEEDS:
        r = evaluate_model(model, tok, [s])["samples"][0]
        sb = SyntheticSensorSandbox(s)
        r.update({"thermal_c": sb.thermal_c, "correct": r["submitted_env"] == r["true_regime"]})
        rows.append(r)
        print("EP", json.dumps(r), flush=True)
    out = {"cfg": meta["cfg"], "episodes": rows,
           "env_acc": sum(r["correct"] for r in rows) / len(rows)}
    Path(__file__).with_name("results").joinpath("heldout_episodes.json").write_text(json.dumps(out, indent=2))
    print("ENV_ACC", out["env_acc"])


if __name__ == "__main__":
    main()
