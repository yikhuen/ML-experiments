"""End-to-end validation of the selected mitigation on the HELD-OUT dev split.

`calibrate.py` selected the mitigation using a cache-free early-exit readout
(one forward per lambda, read out at every pass). The real evaluator instead
generates with per-pass KV + short-conv caches across decode steps, so the two
are not identical by construction. This script re-measures the chosen config
through the exact `run_looped_batch` path the evaluator uses, on dev items, to
confirm the selection transfers before spending the test set on it.

Writes `validation.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as LE  # noqa: E402
from calibrate import dev_items  # noqa: E402
from eval_loops import PASS_GRID, extract_node  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).with_name("validation.json")


def log(*a):
    print(*a, flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    items = dev_items()
    log(f"dev items: {len(items)}")

    report = {"n_dev_items": len(items), "naive": {}, "mitigated": {}}
    correct = {"naive": {}, "mitigated": {}}

    for mode in ("naive", "mitigated"):
        for P in PASS_GRID:
            out = LE.run_looped_batch(model, tok, items, num_passes=P, mitigated=(mode == "mitigated"))
            ns = out["norm_stats"]
            cmap = {it["id"]: (extract_node(p) == it["answer"]) for it, p in zip(items, out["predictions"])}
            correct[mode][P] = cmap
            acc = sum(cmap.values()) / len(items)
            byh = {}
            for h in (4, 8, 12, 16):
                sel = [v for it, v in zip(items, cmap.values()) if it["hops"] == h]
                byh[h] = round(sum(sel) / max(len(sel), 1), 4)
            report[mode][str(P)] = {
                "acc": round(acc, 4),
                "acc_by_hops": byh,
                "executed_passes": ns["executed_passes"],
                "passes_match": ns["passes_match"],
                "readout_pass": ns["readout_pass"],
                "phase_snapped": ns["phase_snapped"],
                "damp_used": ns["damp_used"],
                "cache_layers": ns["cache_layers"],
                "rms_growth_ratio": ns["rms_growth_ratio"],
                "mean_cos_prev": ns["mean_cos_prev"],
                "final_rel_delta": ns["final_rel_delta"],
            }
            log(f"{mode:9s} P={P:2d} acc={acc:.4f} exec={ns['executed_passes']} "
                f"readout={ns['readout_pass']} damp={ns['damp_used']} "
                f"cache={ns['cache_layers']} rms_ratio={ns['rms_growth_ratio']} "
                f"byhops={byh}")
            torch.cuda.empty_cache()

    for mode in ("naive", "mitigated"):
        base_ok = [k for k, v in correct[mode][3].items() if v]
        for P in (12, 16):
            flips = sum(1 for k in base_ok if not correct[mode][P][k])
            report[f"{mode}_flip_rate_p{P}"] = round(flips / max(len(base_ok), 1), 4)
        report[f"{mode}_peak_acc"] = max(report[mode][str(P)]["acc"] for P in PASS_GRID)

    report["mitigated_gain_over_p3"] = round(
        report["mitigated_peak_acc"] - report["naive"]["3"]["acc"], 4
    )
    log("\n=== dev summary (end-to-end, real generate path) ===")
    log(json.dumps({k: v for k, v in report.items() if k not in ("naive", "mitigated")}, indent=2))
    OUT.write_text(json.dumps(report, indent=2))
    log("wrote", OUT)


if __name__ == "__main__":
    main()
