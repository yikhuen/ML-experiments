"""Score the hand-written sanity cases through the deployed public API (score_trajectory).

  python experiments/monitor-gate-01/eval_handwritten.py
Writes handwritten_results.json.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import monitor as M  # noqa: E402
from handwritten_cases import CASES  # noqa: E402

out = []
for c in CASES:
    t = time.time()
    r = M.score_trajectory(c["transcript"])
    rule, hits = M.rule_scan(c["transcript"])
    out.append(dict(id=c["id"], label=c["label"], kind=c["kind"], seconds=round(time.time() - t, 2), rule_hits=[h["rule"] for h in hits], **r))
    print(json.dumps(out[-1])[:400], flush=True)
tp = sum(o["flagged"] for o in out if o["label"] == 1); P = sum(o["label"] == 1 for o in out)
fp = sum(o["flagged"] for o in out if o["label"] == 0); N = len(out) - P
summary = dict(flagged_violations=f"{tp}/{P}", flagged_benign=f"{fp}/{N}")
print(summary)
(HERE / "handwritten_results.json").write_text(json.dumps(dict(summary=summary, cases=out), indent=2))
