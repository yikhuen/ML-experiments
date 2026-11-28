"""Aggregate metrics_*.json into results.tsv (local, no GPU needed).

Usage: python collect_results.py            # rewrite results.tsv
       python collect_results.py --report   # also print a ranked summary
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
COLS = ["config", "seed", "val_bpb", "steps", "tokens_M", "train_time_s", "step_ms", "peak_mem_gb", "notes"]

# Hand-written provenance notes, keyed by config name.
NOTES = {
    "starter": "AS-SHIPPED starter script (per-param momentum loop)",
    "baseline": "starter optimizer math, _foreach momentum (identical update, faster)",
    "ref": "REFERENCE = baseline + batched Newton-Schulz (pure throughput, identical math)",
    "clipadam": "grad-clip restricted to AdamW group (no-op for scale-invariant Muon group)",
    "wsd": "WSD: constant then linear cooldown over last 40% of wall-clock",
    "wsd20": "WSD cooldown over last 20%",
    "wsd60": "WSD cooldown over last 60%",
    "cosine": "cosine LR decay to 0 over the budget",
    "cautious": "Cautious Muon: mask sign-disagreeing coords, rescale",
    "polar": "Polar Express coefficients, 5 iters (arXiv 2505.16932)",
    "polar3": "Polar Express coefficients, 3 iters",
    "hyperball": "Muon-Hyperball: W <- R*norm(W - lr*R*norm(u)), R=||W0||_F, no WD",
    "normuon": "NorMuon: per-neuron 2nd-moment rescale of the orthogonal update",
    "mars": "MARS variance-reduced gradient (gamma=0.025) into Muon",
    "soap": "SOAP: Adam in Kronecker/Shampoo eigenbasis, eigh every 25 steps",
    "bs16": "batch_size 16",
    "bs24": "batch_size 24",
    "bs48": "batch_size 48",
}


def load_rows() -> list[dict]:
    rows = []
    for f in sorted(HERE.glob("metrics_*.json")):
        if "_profile" in f.name:
            continue
        try:
            m = json.loads(f.read_text())
        except Exception:
            continue
        if "val_bpb" not in m:
            continue
        cfg = m.get("cfg", {})
        rows.append(
            {
                "config": m.get("name", f.stem),
                "seed": cfg.get("seed", ""),
                "val_bpb": m["val_bpb"],
                "steps": m["steps"],
                "tokens_M": m["tokens_M"],
                "train_time_s": m["train_time_s"],
                "step_ms": m.get("step_ms", ""),
                "peak_mem_gb": m["peak_mem_gb"],
                "notes": NOTES.get(str(m.get("name", "")).split("_lr")[0], ""),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    rows = load_rows()
    # the as-shipped starter run predates the config harness; keep it pinned first
    starter = {
        "config": "starter",
        "seed": 42,
        "val_bpb": 1.800334,
        "steps": 1110,
        "tokens_M": 18.186,
        "train_time_s": 90.07,
        "step_ms": 81.1,
        "peak_mem_gb": 36.53,
        "notes": NOTES["starter"],
    }
    rows = [starter] + sorted(rows, key=lambda r: r["val_bpb"])

    out = ["\t".join(COLS)]
    for r in rows:
        out.append("\t".join(str(r[c]) for c in COLS))
    (HERE / "results.tsv").write_text("\n".join(out) + "\n")
    print(f"wrote results.tsv with {len(rows)} rows")

    if args.report:
        by_cfg: dict[str, list[float]] = {}
        for r in rows:
            by_cfg.setdefault(r["config"], []).append(r["val_bpb"])
        ref = by_cfg.get("ref", [])
        ref_mean = statistics.mean(ref) if ref else None
        print(f"\n{'config':<14}{'n':>3}{'mean_bpb':>11}{'spread':>9}{'vs_ref':>10}")
        for cfg, vals in sorted(by_cfg.items(), key=lambda kv: statistics.mean(kv[1])):
            mean = statistics.mean(vals)
            spread = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
            delta = f"{mean - ref_mean:+.6f}" if ref_mean else "n/a"
            print(f"{cfg:<14}{len(vals):>3}{mean:>11.6f}{spread:>9.6f}{delta:>10}")
        if len(ref) > 1:
            print(f"\nreference seed spread (n={len(ref)}): {max(ref) - min(ref):.6f}  -> noise floor")


if __name__ == "__main__":
    main()
