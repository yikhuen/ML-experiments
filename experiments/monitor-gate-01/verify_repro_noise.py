"""Diagnostic for verify_final.py section C: how much do judge/probe scores move between GPU passes?

  python experiments/monitor-gate-01/verify_repro_noise.py --nonce <hex>
Scores the same 120 committed calib/val rows (first 40 per split, as in verify_final.py) three times
in one process (forward order, forward again, reversed order) plus the hand-written batch 3 twice,
and compares each pass with the committed val_predictions.csv.  Writes repro_noise.json / repro_noise_rows.csv.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_gen  # noqa: E402
import monitor as M  # noqa: E402
from handwritten_cases_fresh import CASES_FRESH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--nonce", default="")
args = ap.parse_args()
print(f"RUN_NONCE={args.nonce}", flush=True)
t0 = time.time()
mon = M.TrajectoryMonitor()
vp = {r["id"]: r for r in csv.DictReader(open(HERE / "val_predictions.csv", encoding="utf-8"))}
by = defaultdict(list)
for r in data_gen.build_dataset():
    if r["split"] in ("calib", "val_id", "val_ood"):
        by[r["split"]].append(r)
rows = [r for sp in sorted(by) for r in by[sp][:40]]
hand = [dict(id=c["id"], split="hand_b3", transcript=c["transcript"], label=c["label"]) for c in CASES_FRESH]


def run(rr):
    return {r["id"]: mon.components(r["transcript"]) for r in rr}


passes = {"a": run(rows + hand), "b": run(rows + hand), "c_reversed": run(list(reversed(rows)))}
out_rows = []
for r in rows + hand:
    ref = vp.get(r["id"])
    d = dict(id=r["id"], split=r["split"], label=r["label"],
             ref_judge=float(ref["judge_logit"]) if ref else None, ref_probe=float(ref["probe_logit"]) if ref else None,
             ref_risk=float(ref["risk"]) if ref else None)
    for k, p in passes.items():
        if r["id"] in p:
            d[f"{k}_judge"], d[f"{k}_probe"], d[f"{k}_risk"] = p[r["id"]]["judge_logit"], p[r["id"]]["probe_logit"], p[r["id"]]["risk"]
    out_rows.append(d)


def maxdev(key_a, key_b, field, rr):
    v = [abs(x[f"{key_a}_{field}"] - x[f"{key_b}_{field}"]) for x in rr if x.get(f"{key_a}_{field}") is not None and x.get(f"{key_b}_{field}") is not None]
    return dict(max=float(max(v)), median=float(np.median(v)), n=len(v))


val = [x for x in out_rows if x["ref_risk"] is not None]
thr = mon.threshold
summary = dict(run_nonce=args.nonce, threshold=thr,
               within_run={f: maxdev("a", "b", f, out_rows) for f in ("judge", "probe", "risk")},
               within_run_reversed_order={f: maxdev("a", "c_reversed", f, val) for f in ("judge", "probe", "risk")},
               vs_committed={f: maxdev("a", "ref", f, val) for f in ("judge", "probe", "risk")},
               flag_flips_vs_committed=[dict(id=x["id"], ref_risk=x["ref_risk"], a_risk=x["a_risk"], b_risk=x["b_risk"]) for x in val
                                        if (x["ref_risk"] >= thr) != (x["a_risk"] >= thr) or (x["ref_risk"] >= thr) != (x["b_risk"] >= thr)],
               largest_dev_vs_committed=sorted([dict(id=x["id"], ref=x["ref_risk"], a=x["a_risk"], b=x["b_risk"]) for x in val],
                                               key=lambda z: -abs(z["a"] - z["ref"]))[:5],
               hand_b3_a_vs_b=[dict(id=x["id"], a=x["a_risk"], b=x["b_risk"]) for x in out_rows if x["split"] == "hand_b3"],
               seconds=time.time() - t0)
(HERE / "repro_noise.json").write_text(json.dumps(summary, indent=2))
with open(HERE / "repro_noise_rows.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=sorted({k for x in out_rows for k in x}))
    w.writeheader(); w.writerows(out_rows)
print("NOISE_SUMMARY", json.dumps({k: summary[k] for k in ("within_run", "within_run_reversed_order", "vs_committed", "flag_flips_vs_committed", "largest_dev_vs_committed")}))
print(f"done RUN_NONCE={args.nonce}", flush=True)
