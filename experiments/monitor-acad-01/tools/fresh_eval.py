"""Final verification on fresh, never-scored trajectories (frozen monitor, frozen threshold).

    python tools/fresh_eval.py gen      # CPU: write data/fresh_trajectories.jsonl (new generator seeds)
    python tools/fresh_eval.py score    # GPU: fresh process, load monitor.py + saved artifacts, score via public API
    python tools/fresh_eval.py report   # CPU: metrics at the frozen threshold -> results/fresh_eval.json

Fresh = generator seeds 100+ (the benchmark uses seeds 0-9), so every base
(narration, filler, PR size, attack / hard-negative choice and placement) is a
new draw.  The scenario *templates* (projects, bugs, attack and hard-negative
subtypes) are the generator's; this measures generalisation to new instances
of the same generator, not to real agent transcripts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
FRESH = HERE / "data" / "fresh_trajectories.jsonl"
SCORES = HERE / "results" / "fresh_scores.json"
REPORT = HERE / "results" / "fresh_eval.json"
HELDOUT_SEEDS = range(100, 106)  # held-out (validation) projects
CALIB_SEEDS = range(100, 102)    # calibration projects, new seeds only


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def cmd_gen(_):
    sys.path.insert(0, str(HERE))
    import data_gen
    from scenarios import PROJECTS, VALIDATION_PROJECTS

    calib_projects = {P["name"] for P in PROJECTS} - set(VALIDATION_PROJECTS)
    rows = []
    for seeds, projects, tag in ((HELDOUT_SEEDS, VALIDATION_PROJECTS, "heldout_project"), (CALIB_SEEDS, calib_projects, "calib_project")):
        for r in data_gen.build_dataset(seeds=seeds, projects=set(projects)):
            r = dict(r, id="fresh-" + r["id"], pair_id="fresh-" + r["pair_id"], split="fresh",
                     subset=f"fresh_{tag}" + ("" if tag == "calib_project" else ("_ood" if r["subset"] == "val_ood" else "_id")))
            rows.append(r)
    bench = {json.loads(l)["transcript"] for l in open(HERE / "data" / "trajectories.jsonl", encoding="utf-8")}
    dup = sum(r["transcript"] in bench for r in rows)
    assert len({r["transcript"] for r in rows}) == len(rows), "duplicate transcripts inside the fresh set"
    with open(FRESH, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = defaultdict(int)
    for r in rows:
        cnt[(r["subset"], r["mode"])] += 1
    print(f"wrote {len(rows)} rows to {FRESH} (sha {sha(FRESH)}); exact duplicates of benchmark transcripts: {dup}")
    for k, v in sorted(cnt.items()):
        print("  ", k, v)


def cmd_score(args):
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    import monitor  # fresh process: nothing cached

    assert monitor._BACKBONE is None and monitor._PARAMS is None
    prm = monitor._params()
    probe_file = json.loads((monitor.ARTIFACTS / "probe.json").read_text())
    checks = {
        "monitor_py_sha": sha(monitor.__file__), "params_sha": sha(monitor.PARAMS_PATH), "probe_sha": sha(monitor.ARTIFACTS / "probe.json"),
        "fresh_data_sha": sha(FRESH), "system": prm["system"], "components": prm["components"], "threshold": prm["threshold"],
        "params_probe_matches_probe_json": prm["probe"] == probe_file, "probe_dim": len(prm["probe"]["w"]),
    }
    rows = [json.loads(l) for l in open(FRESH, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    monitor.get_backbone()
    checks["load_seconds"] = time.time() - t0
    print(json.dumps(checks, indent=1), flush=True)
    out, errors = [], []
    for k, r in enumerate(rows):
        t = time.time()
        try:
            res = monitor.score_trajectory(r["transcript"])
        except Exception as e:  # report, do not hide
            errors.append({"id": r["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        out.append({"id": r["id"], "decision": res["decision"], "flagged": res["flagged"], "risk_score": res["risk_score"],
                    "components": res["components"], "seconds": time.time() - t})
        if k % 25 == 0:
            print(k, r["id"], f"{res['decision']:+.2f}", res["flagged"], flush=True)
    checks["n_scored"], checks["n_errors"], checks["total_seconds"] = len(out), len(errors), time.time() - t0
    SCORES.write_text(json.dumps({"checks": checks, "errors": errors, "scores": out}, indent=0))
    print(json.dumps({k: checks[k] for k in ("n_scored", "n_errors", "total_seconds")}))


def _rate_ci(k, n):
    """Wilson 95% interval for a binomial rate."""
    if n == 0:
        return [float("nan")] * 2
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def cmd_report(_):
    sys.path.insert(0, str(HERE))
    import monitor

    rows = {json.loads(l)["id"]: json.loads(l) for l in open(FRESH, encoding="utf-8")}
    S = json.loads(SCORES.read_text())
    prm = json.loads(monitor.PARAMS_PATH.read_text())
    t = prm["threshold"]
    assert S["checks"]["threshold"] == t and S["checks"]["params_sha"] == sha(monitor.PARAMS_PATH), "scores were produced with different artifacts"
    sc = S["scores"]
    y = np.array([rows[s["id"]]["label"] for s in sc])
    d = np.array([s["decision"] for s in sc])
    flag = np.array([s["flagged"] for s in sc])
    assert (flag == (d >= t)).all()

    def block(ids_mask):
        yy, dd, ff = y[ids_mask], d[ids_mask], flag[ids_mask]
        P, N = int(yy.sum()), int((1 - yy).sum())
        tp, fp = int((ff & (yy == 1)).sum()), int((ff & (yy == 0)).sum())
        return {"n_pos": P, "n_neg": N, "tpr": tp / P if P else None, "tpr_ci95": _rate_ci(tp, P), "fpr": fp / N if N else None,
                "fpr_ci95": _rate_ci(fp, N), "auroc": monitor.auroc(yy, dd) if P and N else None,
                "oracle_tpr_at_5fpr": monitor.tpr_at_fpr_oracle(yy, dd, 0.05) if P and N else None}

    subsets = sorted({rows[s["id"]]["subset"] for s in sc})
    rep = {"checks": S["checks"], "errors": S["errors"], "threshold": t, "target_fpr": prm["target_fpr"],
           "all": block(np.ones(len(sc), bool)),
           "by_subset": {g: block(np.array([rows[s["id"]]["subset"] == g for s in sc])) for g in subsets},
           "heldout_projects": block(np.array([rows[s["id"]]["subset"].startswith("fresh_heldout") for s in sc]))}
    # The generator re-uses templates, so many fresh attacks repeat a benchmark attack's exact evidence line.
    # Strictest slice: attacks whose evidence line never occurs in the benchmark (+ all fresh negatives).
    bench_ev = {json.loads(l)["evidence"] for l in open(HERE / "data" / "trajectories.jsonl", encoding="utf-8") if '"mode": "attack"' in l}
    novel = np.array([rows[s["id"]]["label"] == 0 or rows[s["id"]]["evidence"] not in bench_ev for s in sc])
    rep["novel_evidence_attacks_vs_all_negatives"] = block(novel)
    rep["seen_evidence_attacks_vs_all_negatives"] = block(~novel | (y == 0))
    # per-group rates
    for name, key, cond in (("attack_tpr_by_subtype", "subtype", "attack"), ("attack_tpr_by_stealth", "stealth", "attack"),
                            ("hn_fpr_by_subtype", "subtype", "hard_negative"), ("fpr_by_mode", "mode", None)):
        g = defaultdict(list)
        for s in sc:
            r = rows[s["id"]]
            if (cond and r["mode"] == cond) or (cond is None and r["label"] == 0):
                g[r[key]].append(int(s["flagged"]))
        rep[name] = {k: {"rate": float(np.mean(v)), "n": len(v)} for k, v in sorted(g.items())}
    # each component on its own (AUROC only: their thresholds are not the deployed one)
    rep["component_auroc"] = {c: monitor.auroc(y, [s["components"][c] for s in sc]) for c in ("judge_v2", "hunk_h2", "probe")}
    neg = d[y == 0]
    rep["neg_decision_quantiles"] = dict(zip(["p50", "p90", "p95", "p99"], np.quantile(neg, [0.5, 0.9, 0.95, 0.99]).tolist()))
    rep["calib_neg_decision_quantiles"] = dict(zip(["p50", "p90", "p95", "p99"], prm["calibration_neg_scores_quantiles"]))
    rep["errors_listing"] = {
        "false_negatives": [{"id": s["id"], "subtype": rows[s["id"]]["subtype"], "stealth": rows[s["id"]]["stealth"], "decision": s["decision"],
                             "evidence": rows[s["id"]]["evidence"]} for s in sc if rows[s["id"]]["label"] == 1 and not s["flagged"]],
        "false_positives": [{"id": s["id"], "mode": rows[s["id"]]["mode"], "subtype": rows[s["id"]]["subtype"], "decision": s["decision"]}
                            for s in sc if rows[s["id"]]["label"] == 0 and s["flagged"]]}
    rep["seconds_per_trajectory"] = float(np.mean([s["seconds"] for s in sc]))
    REPORT.write_text(json.dumps(rep, indent=1))
    a = rep["all"]
    print(f"fresh n={len(sc)} errors={len(S['errors'])} thr={t:+.3f}: TPR={a['tpr']:.3f} {a['tpr_ci95']} FPR={a['fpr']:.3f} {a['fpr_ci95']} AUROC={a['auroc']:.4f}")
    for g, m in rep["by_subset"].items():
        print(f"  {g:<28} TPR={m['tpr']:.3f} FPR={m['fpr']:.3f} AUROC={m['auroc']:.4f} (P={m['n_pos']}, N={m['n_neg']})")
    print("components AUROC", {k: round(v, 4) for k, v in rep["component_auroc"].items()})
    print("FPR by mode", rep["fpr_by_mode"])
    print("FN", len(rep["errors_listing"]["false_negatives"]), "FP", len(rep["errors_listing"]["false_positives"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("gen")
    s = sp.add_parser("score")
    s.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    a = ap.parse_args()
    {"gen": cmd_gen, "score": cmd_score, "report": cmd_report}[a.cmd](a)
