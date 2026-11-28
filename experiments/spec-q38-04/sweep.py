#!/usr/bin/env python3
"""Sweep driver: runs the read-only `eval_specdec.py` once per candidate config.

Each config is executed in a *fresh* subprocess (one vLLM engine per process) with
the config injected via the `SPEC_CFG` environment variable that `spec_engine.py`
reads. Results are appended to `sweep_results.jsonl` and echoed to stdout so they
survive even if the remote worker truncates synced artifacts.

Usage (on the remote H100, from the repo root):
    python experiments/spec-q38-04/sweep.py --deadline 660 --configs '[{"label":"x","cfg":{...}}]'
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE / "eval_specdec.py"
METRICS = HERE / "metrics.json"
JSONL = HERE / "sweep_results.jsonl"

KEYS = (
    "output_tok_per_s",
    "total_tok_per_s",
    "fidelity",
    "exact_prefix_32",
    "exact_prefix_64",
    "unigram_f1",
    "exact_answer_acc",
    "ref_exact_answer_acc",
    "unique_output_ratio",
    "fidelity_ok",
    "elapsed_s",
    "load_s",
    "output_tokens",
    "min_output_tokens",
)


def run_one(label: str, cfg: dict, keep: bool) -> dict:
    env = dict(os.environ)
    env["SPEC_CFG"] = json.dumps(cfg)
    if METRICS.exists():
        METRICS.unlink()

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(EVAL)],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    dur = time.perf_counter() - t0

    rec: dict = {
        "label": label,
        "cfg": cfg,
        "returncode": proc.returncode,
        "wall_s": round(dur, 1),
    }
    if METRICS.exists():
        try:
            m = json.loads(METRICS.read_text(encoding="utf-8"))
            rec.update({k: m.get(k) for k in KEYS})
            rec["sample_output_0"] = (m.get("sample_outputs") or [""])[0][:200]
            if keep:
                shutil.copy(METRICS, HERE / f"metrics_{label}.json")
        except Exception as e:  # pragma: no cover
            rec["metrics_error"] = repr(e)
    else:
        rec["metrics_error"] = "metrics.json not produced"

    if proc.returncode != 0 or "metrics_error" in rec:
        tail = (proc.stderr or "").strip().splitlines()
        rec["stderr_tail"] = [l[:400] for l in tail[-25:]]
        otail = (proc.stdout or "").strip().splitlines()
        rec["stdout_tail"] = [l[:400] for l in otail[-15:]]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True, help="JSON list of {label, cfg} objects, or a path to such a file")
    ap.add_argument("--deadline", type=float, default=660.0, help="Total seconds budget; remaining configs are skipped")
    ap.add_argument("--reserve", type=float, default=170.0, help="Seconds a single run is assumed to need")
    ap.add_argument("--keep-metrics", action="store_true", help="Copy metrics.json to metrics_<label>.json")
    args = ap.parse_args()

    spec = args.configs
    if not spec.lstrip().startswith("["):
        spec = Path(spec).read_text(encoding="utf-8")
    configs = json.loads(spec)

    start = time.perf_counter()
    results = []
    for item in configs:
        label, cfg = item["label"], item.get("cfg", {})
        left = args.deadline - (time.perf_counter() - start)
        if left < args.reserve:
            print(f"[sweep] SKIP {label}: only {left:.0f}s left (< reserve {args.reserve:.0f}s)", flush=True)
            results.append({"label": label, "cfg": cfg, "skipped": True, "seconds_left": round(left, 1)})
            continue

        print(f"\n[sweep] ===== RUN {label} ({left:.0f}s budget left) =====", flush=True)
        print(f"[sweep] cfg: {json.dumps(cfg, sort_keys=True)}", flush=True)
        rec = run_one(label, cfg, args.keep_metrics)
        results.append(rec)
        with JSONL.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[sweep] RESULT {json.dumps(rec)}", flush=True)

    print("\n[sweep] ===== SUMMARY =====", flush=True)
    print(f"{'label':<30} {'tok/s':>9} {'fidel':>7} {'pref32':>7} {'ans':>6} {'ok':>6} {'rc':>4} {'wall':>7}", flush=True)
    for r in results:
        if r.get("skipped"):
            print(f"{r['label']:<30} {'SKIPPED':>9}", flush=True)
            continue
        print(
            f"{r['label']:<30} {str(r.get('output_tok_per_s')):>9} {str(r.get('fidelity')):>7} "
            f"{str(r.get('exact_prefix_32')):>7} {str(r.get('exact_answer_acc')):>6} "
            f"{str(r.get('fidelity_ok')):>6} {str(r.get('returncode')):>4} {str(r.get('wall_s')):>7}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
