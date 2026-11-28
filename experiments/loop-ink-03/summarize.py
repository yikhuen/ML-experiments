"""Render `metrics.json` as a readable loop-depth scaling report.

    python experiments/loop-ink-03/summarize.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def ci95(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(max(acc * (1 - acc), 1e-12) / n)


def main() -> None:
    path = Path(__file__).with_name("metrics.json")
    if not path.exists():
        raise SystemExit(f"{path} not found - run eval_loops.py first")
    r = json.loads(path.read_text())
    n = r["n_items"]
    grid = r["pass_grid"]

    print(f"model: {r['model_id']}   n_items: {n}   pass grid: {grid}")
    print(f"(95% CI half-width at acc=0.25 with n={n}: +/-{ci95(0.25, n):.3f})\n")

    for mode in ("naive", "mitigated"):
        print(f"=== {mode.upper()} ===")
        hdr = f"{'P':>3} {'acc':>6} {'+/-':>6} {'h4':>5} {'h8':>5} {'h12':>5} {'h16':>5}"
        hdr += f" {'norm1':>7} {'normP':>7} {'growth':>7} {'cosF':>6} {'osc':>7} {'dec':>5}"
        if mode == "mitigated":
            hdr += f" {'halt%':>6} {'haltP':>6} {'saved':>6}"
        print(hdr)
        for p in grid:
            e = r[mode][str(p)]
            ns = e.get("norm_stats", {}) or {}
            nb = ns.get("hidden_norm_by_pass", {}) or {}
            keys = sorted(nb, key=int)
            n1 = nb.get(keys[0]) if keys else None
            nP = nb.get(keys[-1]) if keys else None
            ah = e["acc_by_hops"]
            row = (
                f"{p:>3} {e['acc']:>6.3f} {ci95(e['acc'], n):>6.3f} "
                f"{ah['4']:>5.2f} {ah['8']:>5.2f} {ah['12']:>5.2f} {ah['16']:>5.2f} "
                f"{(n1 if n1 is not None else float('nan')):>7.1f} "
                f"{(nP if nP is not None else float('nan')):>7.1f} "
                f"{(ns.get('norm_growth_ratio') or float('nan')):>7.3f} "
                f"{(ns.get('cos_final') or float('nan')):>6.3f} "
                f"{(ns.get('oscillation_index') or float('nan')):>7.4f} "
                f"{(ns.get('cos_decrease_rate') or float('nan')):>5.2f}"
            )
            if mode == "mitigated":
                row += (
                    f" {(ns.get('halt_fraction') or 0) * 100:>6.1f} "
                    f"{(ns.get('halt_pass_mean') or float('nan')):>6.2f} "
                    f"{(ns.get('loop_work_saved_frac') or 0) * 100:>5.1f}%"
                )
            print(row)
        print(
            f"  peak acc: {r[f'{mode}_peak_acc']:.4f}   "
            f"overthinking flip rate  p12: {r[f'{mode}_overthinking_flip_rate_p12']:.4f}   "
            f"p16: {r[f'{mode}_overthinking_flip_rate_p16']:.4f}\n"
        )

    print(f"default (trained) P=3 naive acc : {r['default_p3_acc']:.4f}")
    print(f"mitigated peak - naive P=3     : {r['mitigated_gain_over_p3']:+.4f}")
    print(
        "flip-rate reduction p16        : "
        f"{r['naive_overthinking_flip_rate_p16'] - r['mitigated_overthinking_flip_rate_p16']:+.4f}"
    )
    print("\nColumns: norm1/normP = end-of-core hidden-state L2 at the first/last pass;")
    print("growth = normP/norm1; cosF = cosine(last pass, previous pass); osc = mean |d cosine|;")
    print("dec = fraction of pass steps where the cosine fell (oscillation, not convergence).")


if __name__ == "__main__":
    main()
