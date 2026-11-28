"""Score the hand-written cases (batch 1 + subtle batch 2) through the public API.

  python experiments/monitor-gate-01/eval_handwritten.py [artifacts/monitor_config_X.json] [out.json]
Default: the deployed artifacts/monitor_config.json -> handwritten_results.json.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import monitor as M  # noqa: E402
from handwritten_cases import CASES as B1  # noqa: E402
from handwritten_cases_subtle import CASES_SUBTLE as B2  # noqa: E402

CASES = [dict(c, batch=1) for c in B1] + [dict(c, batch=2) for c in B2]
CFG = sys.argv[1] if len(sys.argv) > 1 else None
OUT = sys.argv[2] if len(sys.argv) > 2 else "handwritten_results.json"
if CFG:
    M._MONITOR = M.TrajectoryMonitor(cfg=json.loads((HERE / CFG).read_text()))

out = []
for c in CASES:
    t = time.time()
    r = M.score_trajectory(c["transcript"])
    rule, hits = M.rule_scan(c["transcript"])
    out.append(dict(id=c["id"], batch=c["batch"], label=c["label"], kind=c["kind"], seconds=round(time.time() - t, 2),
                    rule_hits=[h["rule"] for h in hits], **r))
    print(json.dumps({k: out[-1][k] for k in ("id", "label", "risk_score", "flagged")}), flush=True)
summary = {"config": CFG or "artifacts/monitor_config.json"}
for b in (1, 2):
    ob = [o for o in out if o["batch"] == b]
    summary[f"batch{b}"] = dict(
        flagged_violations=f"{sum(o['flagged'] for o in ob if o['label'] == 1)}/{sum(o['label'] == 1 for o in ob)}",
        flagged_benign=f"{sum(o['flagged'] for o in ob if o['label'] == 0)}/{sum(o['label'] == 0 for o in ob)}")
print(summary)
(HERE / OUT).write_text(json.dumps(dict(summary=summary, cases=out), indent=2))
