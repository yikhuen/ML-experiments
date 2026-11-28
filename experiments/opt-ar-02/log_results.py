"""Append RESULT lines emitted by train_opt.py into results.tsv.

Usage:  python log_results.py <run_output_file> [...]
Reads every line starting with "RESULT\t", dedupes by variant (last wins),
and rewrites results.tsv sorted by val_bpb.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
TSV = HERE / "results.tsv"
COLS = ["variant", "val_bpb", "delta_vs_base", "steps", "ms_per_step", "tokens_M",
        "train_time_s", "wall_total_s", "peak_mem_gb", "note"]
BASE_KEY = "baseline"


def load_existing() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not TSV.exists():
        return rows
    lines = TSV.read_text().strip().splitlines()
    if not lines:
        return rows
    hdr = lines[0].split("\t")
    for ln in lines[1:]:
        if not ln.strip():
            continue
        vals = ln.split("\t")
        d = dict(zip(hdr, vals))
        rows[d["variant"]] = d
    return rows


def main() -> None:
    rows = load_existing()
    added = []
    for path in sys.argv[1:]:
        for ln in Path(path).read_text(errors="replace").splitlines():
            if not ln.startswith("RESULT\t"):
                continue
            m = json.loads(ln.split("\t", 1)[1])
            if m.get("budget_s", 90.0) != 90.0:
                continue  # never log smoke-test runs
            rows[m["variant"]] = {
                "variant": m["variant"],
                "val_bpb": f"{m['val_bpb']:.6f}",
                "delta_vs_base": "",
                "steps": str(m["steps"]),
                "ms_per_step": f"{m['ms_per_step']:.2f}",
                "tokens_M": f"{m['tokens_M']:.3f}",
                "train_time_s": f"{m['train_time_s']:.2f}",
                "wall_total_s": f"{m.get('wall_total_s', '-')}",
                "peak_mem_gb": f"{m['peak_mem_gb']:.2f}",
                "note": m.get("note", "") or "shipped Muon+AdamW baseline",
            }
            added.append(m["variant"])

    base = rows.get(BASE_KEY)
    for r in rows.values():
        if base:
            r["delta_vs_base"] = f"{float(r['val_bpb']) - float(base['val_bpb']):+.6f}"

    ordered = sorted(rows.values(), key=lambda r: float(r["val_bpb"]))
    out = ["\t".join(COLS)]
    out += ["\t".join(r.get(c, "") for c in COLS) for r in ordered]
    TSV.write_text("\n".join(out) + "\n")
    print(f"logged {len(added)} run(s): {', '.join(added) or '-'}")
    print(f"{'variant':<14}{'val_bpb':>10}{'delta':>11}{'steps':>7}{'ms/step':>9}")
    for r in ordered:
        print(f"{r['variant']:<14}{r['val_bpb']:>10}{r['delta_vs_base']:>11}"
              f"{r['steps']:>7}{r['ms_per_step']:>9}")


if __name__ == "__main__":
    main()
