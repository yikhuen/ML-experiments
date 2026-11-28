"""Extended-depth probe: pass counts past the evaluator's grid, up to p=24.

The evaluator's grid stops at 16. This probe walks p in {1,2,3,4,6,8,12,16,20,24} for both modes
on the scored benchmark (seed=2026) purely to *measure* the deep-recurrence trajectory -- no
hyperparameter is chosen from it (that happens on held-out seeds in `calibrate_mitigation.py`).

Writes `deep_pass_probe.json`: per-pass hidden-state norm growth, cosine oscillation, halting
depth and accuracy at each depth, which `plot_trajectories.py` renders.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as eng  # noqa: E402
from eval_loops import extract_node, make_multihop_benchmark  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PASSES = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24]
OUT = Path(__file__).with_name("deep_pass_probe.json")


def log(*a):
    print(*a, flush=True)


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    items = make_multihop_benchmark()
    payload: dict = {
        "model_id": MODEL_ID,
        "n_items": len(items),
        "passes": PASSES,
        "note": "measurement only; mitigation hyperparameters were chosen on held-out seeds",
        "mitigation": eng.MITIGATED.__dict__ if hasattr(eng.MITIGATED, "__dict__") else str(eng.MITIGATED),
        "naive": {},
        "mitigated": {},
    }

    for mode in ("naive", "mitigated"):
        for p in PASSES:
            t0 = time.time()
            out = eng.run_looped_batch(model, tok, items, num_passes=p, mitigated=(mode == "mitigated"))
            preds = out["predictions"]
            ok = [extract_node(pr) == it["answer"] for pr, it in zip(preds, items)]
            by_hops: dict[int, list[int]] = {}
            for flag, it in zip(ok, items):
                by_hops.setdefault(it["hops"], []).append(int(flag))
            st = out["norm_stats"]
            payload[mode][str(p)] = {
                "acc": round(sum(ok) / len(ok), 4),
                "n_correct": int(sum(ok)),
                "acc_by_hops": {str(h): round(sum(v) / len(v), 4) for h, v in sorted(by_hops.items())},
                "norm_stats": st,
                "sample_preds": preds[:4],
            }
            log(
                f"{mode:9s} p={p:2d} visits={st['layer_visits_per_forward']:3d} "
                f"acc={sum(ok) / len(ok):.3f} ({sum(ok)}/{len(ok)}) "
                f"rms_growth={st.get('decode_rms_growth')} "
                f"osc={st.get('decode_oscillating_pass_frac')} "
                f"eff={st.get('decode_mean_effective_passes')} {time.time() - t0:.0f}s"
            )
            OUT.write_text(json.dumps(payload, indent=2))

    log(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
