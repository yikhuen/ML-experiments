"""Merge RESULT lines from run logs into the cumulative metrics.json.

`train_opt.py` rewrites metrics.json with only the runs of its own process, so
a multi-batch sweep would otherwise keep just the last batch.  This merges the
full per-run records (including train curves) from saved run logs into
metrics.json, deduped by variant with last-wins, mirroring log_results.py.

Usage:  python merge_metrics.py <run_log> [...]
Runs whose budget_s != 90.0 are ignored, so smoke tests can never land here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
METRICS = HERE / "metrics.json"


def main() -> None:
    runs: dict[str, dict] = {}
    if METRICS.exists():
        existing = json.loads(METRICS.read_text())
        for r in existing.get("runs", [existing] if "variant" in existing else []):
            runs[r["variant"]] = r

    added = []
    for path in sys.argv[1:]:
        for ln in Path(path).read_text(errors="replace").splitlines():
            if not ln.startswith("RESULT\t"):
                continue
            m = json.loads(ln.split("\t", 1)[1])
            if m.get("budget_s", 90.0) != 90.0:
                continue  # never record smoke-test runs
            runs[m["variant"]] = m
            added.append(m["variant"])

    ordered = sorted(runs.values(), key=lambda r: r["val_bpb"])
    METRICS.write_text(json.dumps({"runs": ordered}, indent=2) + "\n")
    print(f"merged {len(added)} run(s): {', '.join(added) or '-'}")
    print(f"metrics.json now holds {len(ordered)} run(s)")


if __name__ == "__main__":
    main()
