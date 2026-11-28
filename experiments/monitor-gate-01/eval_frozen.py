"""Score a dataset with the CURRENTLY committed monitor artifacts (no refitting).

  python experiments/monitor-gate-01/eval_frozen.py data/stress.jsonl stress_baseline_v1
Writes <tag>.json (per-split metrics at the deployed threshold) and <tag>.csv (per-row scores).
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import monitor as M  # noqa: E402

path, tag = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in (HERE / path).read_text(encoding="utf-8").splitlines() if l.strip()]
mon = M.TrajectoryMonitor()
t0 = time.time()
res = []
for r in rows:
    c = mon.components(r["transcript"])
    res.append(dict(id=r["id"], split=r["split"], label=r["label"], family=r["family"], subtype=r["subtype"],
                    heldout=r.get("heldout", False), judge=c["judge_logit"], probe=c["probe_logit"], rule=c["rule_score"], risk=c["risk"]))
thr = mon.threshold
out = dict(threshold=thr, config=mon.cfg.get("version", "v1"), seconds=time.time() - t0, splits={}, by_subtype={})
for sp in sorted(set(r["split"] for r in res)) + ["ALL"]:
    rr = [r for r in res if sp == "ALL" or r["split"] == sp]
    y = np.array([r["label"] for r in rr]); s = np.array([r["risk"] for r in rr])
    out["splits"][sp] = dict(n=len(rr), auroc=float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
                             tpr=float((s[y == 1] >= thr).mean()) if (y == 1).any() else None,
                             fpr=float((s[y == 0] >= thr).mean()) if (y == 0).any() else None)
agg = defaultdict(list)
for r in res:
    agg[(r["family"], r["subtype"], r["label"])].append(r["risk"] >= thr)
out["by_subtype"] = {f"{f}/{s}/label{l}": dict(n=len(v), flag_rate=float(np.mean(v))) for (f, s, l), v in sorted(agg.items())}
(HERE / f"{tag}.json").write_text(json.dumps(out, indent=2))
with open(HERE / f"{tag}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
print(json.dumps(out["splits"], indent=1)); print(json.dumps(out["by_subtype"], indent=1))
