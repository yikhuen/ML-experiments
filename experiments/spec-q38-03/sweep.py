#!/usr/bin/env python3
"""Run `eval_specdec.py` once per named SPEC_PRESET and summarize the results.

Usage (on the remote h100-vllm worker):
    python experiments/spec-q38-03/sweep.py cudagraph cudagraph_async

Each preset runs in a fresh subprocess (so vLLM fully releases the GPU between configs).
`metrics.json` is copied to `metrics_<preset>.json` after each run, and a compact TSV
summary is printed at the end plus written to `sweep_summary.json`.

This script never touches eval_specdec.py or the cached greedy reference.
"""

from __future__ import annotations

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

FIELDS = (
    "output_tok_per_s",
    "total_tok_per_s",
    "fidelity",
    "exact_prefix_32",
    "exact_answer_acc",
    "ref_exact_answer_acc",
    "unique_output_ratio",
    "output_tokens",
    "min_output_tokens",
    "elapsed_s",
    "load_s",
    "fidelity_ok",
)


def run_preset(name: str) -> dict:
    if METRICS.exists():
        METRICS.unlink()
    env = {**os.environ, "SPEC_PRESET": name}
    log = HERE / f"log_{name}.txt"
    print(f"\n{'=' * 78}\n[sweep] >>> preset={name}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(EVAL)],
        env=env,
        cwd=str(HERE),
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - t0
    log.write_text(
        f"$ SPEC_PRESET={name} python eval_specdec.py\n--- STDOUT ---\n{proc.stdout}\n--- STDERR (tail) ---\n{proc.stderr[-20000:]}\n",
        encoding="utf-8",
    )

    row: dict = {"preset": name, "returncode": proc.returncode, "wall_s": round(wall, 1)}
    if METRICS.exists():
        m = json.loads(METRICS.read_text(encoding="utf-8"))
        shutil.copy(METRICS, HERE / f"metrics_{name}.json")
        row.update({k: m.get(k) for k in FIELDS})
    else:
        row["error"] = "no metrics.json produced"

    # Surface the failure reason immediately so a bad preset is cheap to diagnose.
    if proc.returncode != 0:
        print(f"[sweep] preset={name} FAILED rc={proc.returncode}", flush=True)
        print("[sweep] stdout tail:\n" + proc.stdout[-2500:], flush=True)
        print("[sweep] stderr tail:\n" + proc.stderr[-6000:], flush=True)
    else:
        print(f"[sweep] preset={name} ok: {json.dumps({k: row.get(k) for k in FIELDS})}", flush=True)
    return row


def main() -> int:
    presets = sys.argv[1:]
    if not presets:
        print("usage: sweep.py <preset> [<preset> ...]", file=sys.stderr)
        return 2

    rows = [run_preset(p) for p in presets]
    (HERE / "sweep_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n" + "=" * 110)
    print("SWEEP SUMMARY")
    print("=" * 110)
    hdr = ("preset", "out_tok_s", "fidelity", "pref32", "ans_acc", "uniq", "out_toks", "min_toks", "elapsed_s", "load_s", "fid_ok", "rc")
    print("\t".join(hdr))
    for r in rows:
        print("\t".join(str(x) for x in (
            r.get("preset"),
            r.get("output_tok_per_s"),
            r.get("fidelity"),
            r.get("exact_prefix_32"),
            r.get("exact_answer_acc"),
            r.get("unique_output_ratio"),
            r.get("output_tokens"),
            r.get("min_output_tokens"),
            r.get("elapsed_s"),
            r.get("load_s"),
            r.get("fidelity_ok"),
            r.get("returncode"),
        )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
