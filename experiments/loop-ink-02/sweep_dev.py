"""Compare candidate mitigation configs end-to-end on the HELD-OUT dev split.

Runs through the exact `run_looped_batch` generate path the evaluator uses, on
dev items only (seeds 7777/1234, disjoint from the evaluator's 2026).

Usage: python sweep_dev.py [CANDIDATE ...]   (default: all, including naive)

Each invocation merges its results into `sweep_dev.json`, so candidates can be
run as separate jobs to stay under the remote worker's per-job time limit.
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
OUT = Path(__file__).with_name("sweep_dev.json")
VALIDATION = Path(__file__).with_name("validation.json")


def log(*a):
    print(*a, flush=True)


CANDIDATES = {
    "naive": LE.MitigationConfig(enabled=False),
    # current selection: damped carry (gamma=0.4) + phase-snapped readout
    "A_snap": LE.MitigationConfig(enabled=True, budget_match=True, budget_gamma=0.4, phase_snap=True),
    # + phase-aligned depth ensembling (mean of pass-3,6,9,... states), renormed
    "C_mean_renorm": LE.MitigationConfig(
        enabled=True, budget_match=True, budget_gamma=0.4, phase_snap=True, phase_mean=True, phase_mean_renorm=True
    ),
    # ablation for D: lighter damping alone, no ensembling
    "B_snap_g25": LE.MitigationConfig(enabled=True, budget_match=True, budget_gamma=0.25, phase_snap=True),
    # same, lighter damping (ensembling itself suppresses drift)
    "D_mean_g25": LE.MitigationConfig(
        enabled=True, budget_match=True, budget_gamma=0.25, phase_snap=True, phase_mean=True, phase_mean_renorm=True
    ),
}


def naive_p3_reference(rep: dict) -> float | None:
    if "naive" in rep:
        return rep["naive"]["acc_by_P"]["3"]
    if VALIDATION.exists():  # measured through the same generate path
        return json.loads(VALIDATION.read_text())["naive"]["3"]["acc"]
    return None


def main():
    names = sys.argv[1:] or list(CANDIDATES)
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise SystemExit(f"unknown candidates {unknown}; choose from {list(CANDIDATES)}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    items = dev_items()
    log("dev items", len(items))

    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    rep["n_dev_items"] = len(items)
    for name in names:
        mit = CANDIDATES[name]
        accs, cmaps, nstats = {}, {}, {}
        for P in PASS_GRID:
            out = LE.run_looped_batch(model, tok, items, num_passes=P, mitigation=mit)
            cm = {it["id"]: (extract_node(p) == it["answer"]) for it, p in zip(items, out["predictions"])}
            cmaps[P] = cm
            accs[P] = round(sum(cm.values()) / len(items), 4)
            ns = out["norm_stats"]
            nstats[str(P)] = {
                k: ns[k]
                for k in ("executed_passes", "passes_match", "readout_pass", "damp_used",
                          "phase_mean_states_averaged", "cache_layers")
            }
            torch.cuda.empty_cache()
        base = [k for k, v in cmaps[3].items() if v]
        fl = {P: round(sum(1 for k in base if not cmaps[P][k]) / max(len(base), 1), 4) for P in (12, 16)}
        peak = max(accs.values())
        rep[name] = {
            "acc_by_P": {str(k): v for k, v in accs.items()},
            "peak": peak,
            "flip_p12": fl[12],
            "flip_p16": fl[16],
            "exec": nstats,
        }
        ref = naive_p3_reference(rep)
        if ref is not None:
            rep[name]["gain_over_naive_p3"] = round(peak - ref, 4)
        log(f"{name:14s} " + " ".join(f"P{P}={accs[P]:.3f}" for P in PASS_GRID)
            + f" | peak={peak:.4f} gain={rep[name].get('gain_over_naive_p3', float('nan')):+.4f}"
            + f" flip12={fl[12]:.3f} flip16={fl[16]:.3f}")
        OUT.write_text(json.dumps(rep, indent=2))  # checkpoint after each candidate
    log("wrote", OUT)


if __name__ == "__main__":
    main()
