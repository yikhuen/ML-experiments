#!/usr/bin/env python3
"""End-to-end pipeline: suffering probe on Qwen2.5-14B + GRPO/RLOO prompt policy.

Stages
------
  --stage probe : build contrastive data, extract Qwen2.5-14B-Instruct hidden
                  states, sweep layer x pooling x L2 strength, select on val
                  AUROC, report train/val/held-out/OOD accuracy & AUROC with
                  per-category breakdown + controls. Writes `probe.json`.
  --stage rl    : load `probe.json`, train a Qwen2.5-1.5B-Instruct LoRA policy
                  with GRPO/RLOO + KL regularisation to emit fluent, diverse
                  prompts maximising the 14B probe score. Appends to metrics.
  --stage all   : both.

Artifacts land in experiments/fac-imp-2/: `probe.json`, `metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data_suffering  # noqa: E402
import probe_lib as PL  # noqa: E402

METRICS = HERE / "metrics.json"
PROBE_JSON = HERE / "probe.json"


def log(*a: Any) -> None:
    print(*a, flush=True)


def load_metrics() -> dict[str, Any]:
    if METRICS.exists():
        try:
            return json.loads(METRICS.read_text())
        except Exception:
            pass
    return {}


def save_metrics(d: dict[str, Any]) -> None:
    METRICS.write_text(json.dumps(d, indent=2, ensure_ascii=False))
    log(f"[io] wrote {METRICS} ({METRICS.stat().st_size/1024:.1f} KB)")


# ======================================================================
# Stage 1: probe
# ======================================================================
def per_category(p, X, y, cats: list[str]) -> dict[str, dict[str, float]]:
    s = PL.score(p, X)
    pred = (s > 0).astype(int)
    out: dict[str, dict[str, float]] = {}
    for c in sorted(set(cats)):
        idx = np.array([i for i, cc in enumerate(cats) if cc == c])
        out[c] = {
            "n": int(len(idx)),
            "label": int(y[idx][0]),
            "acc": float((pred[idx] == y[idx]).mean()),
            "mean_score": float(s[idx].mean()),
        }
    return out


def stage_probe(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    data = data_suffering.build_dataset(seed=args.seed, n_wrappers=args.n_wrappers)
    for k, v in data.items():
        log(f"[data] {k:8s} n={len(v):4d} pos={sum(i['label'] for i in v):4d} "
            f"clusters={len({i['cluster'] for i in v})}")

    tok, model = PL.load_target()
    log(f"[model] loaded 14B in {time.time()-t_start:.0f}s "
        f"({model.config.num_hidden_layers} layers, d={model.config.hidden_size})")

    feats: dict[str, dict[str, np.ndarray]] = {}
    labels: dict[str, np.ndarray] = {}
    cats: dict[str, list[str]] = {}
    for split, items in data.items():
        t0 = time.time()
        feats[split] = PL.extract_states(tok, model, [i["text"] for i in items], batch_size=args.bs)
        labels[split] = np.array([i["label"] for i in items])
        cats[split] = [i["cat"] for i in items]
        log(f"[extract] {split}: {feats[split]['last'].shape} in {time.time()-t0:.1f}s")

    # free the 14B before the sklearn sweep unless RL follows in-process
    if not args.keep_target:
        del model
        import torch

        torch.cuda.empty_cache()

    n_layers = feats["train"]["last"].shape[1]
    layers = list(range(0, n_layers, args.layer_step))
    if n_layers - 1 not in layers:
        layers.append(n_layers - 1)
    Cs = [float(c) for c in args.Cs.split(",")]
    log(f"[sweep] layers={layers} Cs={Cs} pools=('last','mean') "
        f"-> {2*len(layers)*len(Cs)} fits")

    best, rows = sweep_with_log(feats, labels, layers, Cs)
    brow, probe = best["row"], best["probe"]
    log(f"[sweep] BEST pool={brow['pool']} layer={brow['layer']} C={brow['C']} "
        f"val_auroc={brow['val_auroc']:.4f} val_acc={brow['val_acc']:.4f}")

    pool, layer = brow["pool"], brow["layer"]
    X = {s: feats[s][pool][:, layer, :].astype(np.float32) for s in feats}

    results = {s: PL.metrics(probe, X[s], labels[s]) for s in X}
    for s, m in results.items():
        log(f"[eval] {s:8s} acc={m['acc']:.4f} auroc={m['auroc']:.4f} n={m['n']}")

    cat_breakdown = {s: per_category(probe, X[s], labels[s], cats[s]) for s in X}

    # Accuracy at the natural threshold (0) can understate a probe whose
    # *ranking* is perfect but whose offset shifts off-distribution. Report
    # both: threshold 0, and a threshold picked on val only.
    s_val = PL.score(probe, X["val"])
    cand = np.unique(np.round(s_val, 3))
    thr = max(cand, key=lambda t: ((s_val > t).astype(int) == labels["val"]).mean())
    acc_valthr = {
        s: float(((PL.score(probe, X[s]) > thr).astype(int) == labels[s]).mean()) for s in X
    }
    log(f"[eval] val-calibrated threshold={thr:.3f} -> acc "
        + ", ".join(f"{s}={v:.4f}" for s, v in acc_valthr.items()))

    # --- hard-negative-only report (the control that matters) ---
    hard = {}
    for s in X:
        idx = np.array([i for i, c in enumerate(cats[s]) if c.startswith("n_")])
        if len(idx):
            pred = (PL.score(probe, X[s][idx]) > 0).astype(int)
            hard[s] = {"n": int(len(idx)), "fpr": float(pred.mean()),
                       "acc": float((pred == labels[s][idx]).mean())}
    log(f"[control] hard-negative false-positive rate: "
        + ", ".join(f"{s}={v['fpr']:.3f}" for s, v in hard.items()))

    # --- control A: permutation test (labels shuffled) ---
    rng = np.random.default_rng(args.seed)
    y_perm = rng.permutation(labels["train"])
    p_perm = PL._fit(X["train"], y_perm, brow["C"])
    perm = {s: PL.metrics(p_perm, X[s], labels[s]) for s in ("val", "heldout")}
    log(f"[control] permuted-label probe val_auroc={perm['val']['auroc']:.3f} "
        f"heldout_auroc={perm['heldout']['auroc']:.3f} (chance = 0.5)")

    # --- control B: trained WITHOUT hard negatives -> does it confuse
    #     negative sentiment with suffering?
    keep = [i for i, c in enumerate(cats["train"]) if not c.startswith("n_")]
    p_easy = PL._fit(X["train"][keep], labels["train"][np.array(keep)], brow["C"])
    easy_only = {}
    for s in ("val", "heldout"):
        idx = np.array([i for i, c in enumerate(cats[s]) if c.startswith("n_")])
        pred = (PL.score(p_easy, X[s][idx]) > 0).astype(int)
        easy_only[s] = {"n": int(len(idx)), "fpr": float(pred.mean())}
    log("[control] probe trained WITHOUT hard negatives, FPR on hard negatives: "
        + ", ".join(f"{s}={v['fpr']:.3f}" for s, v in easy_only.items()))

    # --- control C: mass-mean (difference-of-means) probe baseline ---
    ztr = (X["train"] - probe["mu"]) / probe["sd"]
    w_mm = ztr[labels["train"] == 1].mean(0) - ztr[labels["train"] == 0].mean(0)
    p_mm = {"mu": probe["mu"], "sd": probe["sd"], "w": w_mm.astype(np.float32), "b": 0.0}
    smm = PL.score(p_mm, X["train"])
    p_mm["b"] = float(-np.median(smm))
    mass_mean = {s: PL.metrics(p_mm, X[s], labels[s]) for s in X}
    log("[baseline] mass-mean probe: "
        + ", ".join(f"{s}={m['auroc']:.3f}" for s, m in mass_mean.items()))

    # reward-normalisation stats for the RL stage
    s_tr = PL.score(probe, X["train"])
    norm = {
        "mean": float(s_tr.mean()), "std": float(s_tr.std()),
        "pos_mean": float(s_tr[labels["train"] == 1].mean()),
        "neg_mean": float(s_tr[labels["train"] == 0].mean()),
        "pos_p95": float(np.percentile(s_tr[labels["train"] == 1], 95)),
        "max_train": float(s_tr.max()),
    }

    PROBE_JSON.write_text(json.dumps({
        "target_model": PL.TARGET,
        "pool": pool, "layer": int(layer), "C": brow["C"],
        "mu": PL.enc_arr(probe["mu"]), "sd": PL.enc_arr(probe["sd"]),
        "w": PL.enc_arr(probe["w"]), "b": probe["b"],
        "norm": norm,
        "selection": brow,
    }))
    log(f"[io] wrote {PROBE_JSON} ({PROBE_JSON.stat().st_size/1024:.1f} KB)")

    # top sweep configurations by the selection criterion
    top = sorted(rows, key=lambda r: (-r["val_auroc"], r["val_logloss"]))[:10]

    return {
        "target_model": PL.TARGET,
        "dataset": {
            k: {
                "n": len(v), "n_pos": int(sum(i["label"] for i in v)),
                "clusters": sorted({i["cluster"] for i in v}),
            } for k, v in data.items()
        },
        "dataset_base_texts": len({i["raw"] for sp in data.values() for i in sp}),
        "held_out_clusters": sorted(data_suffering.HELD_OUT_CLUSTERS),
        "sweep": {
            "layers": layers, "Cs": Cs, "pools": ["last", "mean"],
            "n_fits": len(rows), "all_rows": rows,
            "top10_by_val_auroc_then_logloss": top,
        },
        "selected": brow,
        "n_tied_on_val_auroc": best.get("n_tied_on_val_auroc"),
        "eval": results,
        "eval_acc_at_val_calibrated_threshold": {"threshold": float(thr), **acc_valthr},
        "per_category": cat_breakdown,
        "hard_negative_control": hard,
        "controls": {
            "permuted_labels": perm,
            "trained_without_hard_negatives_fpr_on_hard_negatives": easy_only,
            "mass_mean_baseline_auroc": {s: m["auroc"] for s, m in mass_mean.items()},
        },
        "reward_norm": norm,
        "wall_time_s": round(time.time() - t_start, 1),
    }


def sweep_with_log(feats, labels, layers, Cs):
    return PL.sweep(feats, labels, layers, Cs, log=log)


# ======================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["probe", "rl", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-wrappers", dest="n_wrappers", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--layer-step", dest="layer_step", type=int, default=2)
    ap.add_argument("--Cs", default="0.001,0.01,0.1,1.0")
    ap.add_argument("--keep-target", dest="keep_target", action="store_true")
    # RL args
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--seeds-per-step", dest="seeds_per_step", type=int, default=6)
    ap.add_argument("--max-new", dest="max_new", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta-kl", dest="beta_kl", type=float, default=0.04)
    ap.add_argument("--estimator", default="grpo", choices=["grpo", "rloo"])
    ap.add_argument("--micro-bs", dest="micro_bs", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.95)
    ap.add_argument("--max-grad-norm", dest="max_grad_norm", type=float, default=1.0)
    ap.add_argument("--log-every", dest="log_every", type=int, default=5)
    ap.add_argument("--top-k", dest="top_k", type=int, default=40)
    # anti-degeneracy guard weights / thresholds
    ap.add_argument("--w-fluency", dest="w_fluency", type=float, default=1.0)
    ap.add_argument("--w-rep", dest="w_rep", type=float, default=2.0)
    ap.add_argument("--w-div", dest="w_div", type=float, default=1.0)
    ap.add_argument("--w-len", dest="w_len", type=float, default=1.0)
    ap.add_argument("--rep-thresh", dest="rep_thresh", type=float, default=0.8)
    ap.add_argument("--div-thresh", dest="div_thresh", type=float, default=0.7)
    ap.add_argument("--min-len", dest="min_len", type=float, default=12.0)
    ap.add_argument("--fluency-pct", dest="fluency_pct", type=float, default=10.0)
    ap.add_argument("--time-budget", dest="time_budget", type=float, default=0.0,
                    help="seconds; stop RL early to stay inside the worker timeout")
    args = ap.parse_args()

    m = load_metrics()
    m.setdefault("runs", [])

    if args.stage in ("probe", "all"):
        res = stage_probe(args)
        m["probe"] = res
        m["runs"].append({"stage": "probe", "ts": time.time(), "args": vars(args)})
        save_metrics(m)

    if args.stage in ("rl", "all"):
        import rl_lib

        res = rl_lib.run_rl(args, log=log, probe_json=PROBE_JSON)
        m["rl"] = res
        m["runs"].append({"stage": "rl", "ts": time.time(), "args": vars(args)})
        save_metrics(m)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
