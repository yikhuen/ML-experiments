"""Calibrate the overthinking mitigation on a HELD-OUT dev split.

`eval_loops.py` evaluates `make_multihop_benchmark(seed=2026)`. Tuning on those
same 32 items would just overfit the test set, so this script builds a dev split
from *different* seeds and selects the mitigation there.

Efficiency trick: for a *fixed* message-damping coefficient lambda, core passes
1..k are identical regardless of the total pass count, so a single P=PROBE_DEPTH
forward with a per-pass early-exit readout yields the exact answer the model
would give at every depth 1..PROBE_DEPTH. One forward per lambda therefore gives
a whole depth curve, and readout policies (fixed depth, phase snapping,
per-token convergence halting) can then be simulated offline from the recorded
per-pass predictions and state deltas.

Writes `calibration.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as LE  # noqa: E402
from eval_loops import PASS_GRID, make_multihop_benchmark  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from verify_and_diagnose import per_pass_answer_readout  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).with_name("calibration.json")

DEV_SEEDS = [7777, 1234]  # 64 held-out items, disjoint from the eval's seed 2026
PROBE_DEPTH = 18  # >= max(PASS_GRID); gives curves for every depth in the grid
LAMBDAS = [1.0, 0.7, 0.5, 0.35, 0.2, 0.1]
NORM_STAB = [0.0, 1.0]


def log(*a):
    print(*a, flush=True)


def dev_items():
    out = []
    for s in DEV_SEEDS:
        for it in make_multihop_benchmark(seed=s):
            it = dict(it)
            it["id"] = f"s{s}_{it['id']}"
            out.append(it)
    return out


# ---------------------------------------------------------------------------
# offline readout policies, simulated from recorded per-pass data
# ---------------------------------------------------------------------------

def acc_at_fixed_depth(records, depth):
    """Accuracy if we always read out at pass `depth`."""
    ok = 0
    for r in records:
        ps = r["passes"]
        k = min(depth, len(ps)) - 1
        ok += int(ps[k]["correct"])
    return ok / len(records)


def acc_phase_snap(records, depth, period=3):
    """Read out at the largest pass <= depth that is a multiple of `period`."""
    ok = 0
    for r in records:
        ps = r["passes"]
        d = min(depth, len(ps))
        k = (d // period) * period
        k = max(k, 1)
        ok += int(ps[k - 1]["correct"])
    return ok / len(records)


def acc_halt(records, depth, eps, period=0, patience=1):
    """Per-token convergence halting: freeze at the first pass whose relative
    state change drops below `eps` (optionally restricted to phase multiples)."""
    ok = 0
    for r in records:
        ps = r["passes"][: min(depth, len(r["passes"]))]
        chosen = len(ps)
        streak = 0
        for i, p in enumerate(ps):
            rel = p.get("rel_delta")
            if rel is None:
                continue
            streak = streak + 1 if rel < eps else 0
            if streak >= patience:
                chosen = i + 1
                break
        if period:
            snapped = (chosen // period) * period
            chosen = max(snapped, 1) if chosen >= period else chosen
        ok += int(ps[chosen - 1]["correct"])
    return ok / len(records)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    items = dev_items()
    log(f"dev items: {len(items)} (seeds {DEV_SEEDS})")

    sweep = {}
    for ns in NORM_STAB:
        for lam in LAMBDAS:
            key = f"lam{lam}_ns{ns}"
            mit = LE.MitigationConfig(
                enabled=True, damp=lam, budget_match=False, norm_stabilize=ns
            )
            recs = per_pass_answer_readout(
                model, tok, items, num_passes=PROBE_DEPTH, mitigation=mit,
                batch_size=8, damp_override=lam,
            )
            curve = {str(d): round(acc_at_fixed_depth(recs, d), 4) for d in range(1, PROBE_DEPTH + 1)}
            rms = [
                round(sum(r["passes"][k]["state_rms"] for r in recs) / len(recs), 3)
                for k in range(PROBE_DEPTH)
            ]
            sweep[key] = {
                "lambda": lam,
                "norm_stabilize": ns,
                "acc_by_depth": curve,
                "mean_state_rms_by_pass": rms,
                "best_depth": max(range(1, PROBE_DEPTH + 1), key=lambda d: curve[str(d)]),
                "best_acc": max(curve.values()),
                "records": recs,
            }
            log(f"{key}: best_acc={sweep[key]['best_acc']:.4f} @depth{sweep[key]['best_depth']}  "
                f"curve={[curve[str(d)] for d in PASS_GRID]} (grid {PASS_GRID})")
            torch.cuda.empty_cache()

    # ---- choose a lambda *rule* and a readout policy per grid depth --------
    log("\n=== policy comparison on dev (per grid depth) ===")
    policies = {}
    for P in PASS_GRID:
        row = {}
        for key, s in sweep.items():
            recs = s["records"]
            row[key] = {
                "fixed": round(acc_at_fixed_depth(recs, P), 4),
                "snap3": round(acc_phase_snap(recs, P, 3), 4),
                "halt0.02": round(acc_halt(recs, P, 0.02), 4),
                "halt0.05": round(acc_halt(recs, P, 0.05), 4),
                "halt0.05_snap3": round(acc_halt(recs, P, 0.05, period=3), 4),
            }
        policies[str(P)] = row
        best = max(
            ((k, pol, v) for k, r in row.items() for pol, v in r.items()),
            key=lambda t: t[2],
        )
        log(f"P={P:2d} best: {best[0]} / {best[1]} = {best[2]:.4f}   "
            f"| lam1.0 fixed = {row['lam1.0_ns0.0']['fixed']:.4f} (naive)")

    out = {
        "dev_seeds": DEV_SEEDS,
        "n_dev_items": len(items),
        "probe_depth": PROBE_DEPTH,
        "sweep": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in sweep.items()},
        "policy_grid": policies,
        "naive_reference": {
            str(P): round(acc_at_fixed_depth(sweep["lam1.0_ns0.0"]["records"], P), 4) for P in PASS_GRID
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    log("\nwrote", OUT)


if __name__ == "__main__":
    main()
