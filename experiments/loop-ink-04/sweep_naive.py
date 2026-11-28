"""Naive loop-depth sweep on calibration seeds: accuracy, flip rates and core-state dynamics for p = lo..hi.

Usage: python experiments/loop-ink-04/sweep_naive.py [lo] [hi] [out_name]
Writes experiments/loop-ink-04/<out_name>.json (default calib_naive_sweep.json).
"""

from __future__ import annotations

import json
import sys
import time

import torch

from calib_common import CALIB_SEEDS, HERE, flip_rate, load, loop_engine, make_items, score


@torch.no_grad()
def main() -> None:
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    out_name = sys.argv[3] if len(sys.argv) > 3 else "calib_naive_sweep"
    model, tok = load()
    items = make_items(CALIB_SEEDS)
    report = {"seeds": list(CALIB_SEEDS), "n_items": len(items), "naive": {}}
    t_all = time.time()
    for p in range(lo, hi + 1):
        rec = loop_engine.PassRecorder(p)
        rec.keep_trace = p == hi
        out = loop_engine.run_looped_batch(model, tok, items, num_passes=p, mitigated=False, recorder=rec)
        sc = score(items, out["predictions"])
        report["naive"][str(p)] = {**sc, "norm_stats": out["norm_stats"], "sample_preds": out["predictions"][:8]}
        print(f"p={p:2d} acc={sc['acc']:.3f} by_hops={sc['acc_by_hops']} t={out['norm_stats']['seconds']}s "
              f"preds={out['predictions'][:5]}", flush=True)
        if p == hi:
            # pairwise cosine between the end-of-core states of all passes at the answer position
            states = torch.cat(rec.trace, dim=1)  # [P, N, H]
            x = torch.nn.functional.normalize(states, dim=-1)
            cosmat = torch.einsum("pnh,qnh->pq", x, x) / x.shape[1]
            report["cos_matrix_last"] = [[round(v, 3) for v in row] for row in cosmat.tolist()]
            report["end_norm_last"] = out["norm_stats"]["end_norm_last"]
            print("cos matrix (rows/cols = pass 1..P), answer position:")
            for i, row in enumerate(cosmat.tolist()):
                print(f"  {i + 1:2d} " + " ".join(f"{v:5.2f}" for v in row))
            for key in ("end_norm_last", "cos_prev_last", "rel_update_last", "update_cos_last",
                        "end_norm_all", "cos_prev_all", "update_cos_all"):
                print(key, out["norm_stats"][key])
        (HERE / f"{out_name}.json").write_text(json.dumps(report, indent=1))
    if "3" in report["naive"]:
        base = report["naive"]["3"]["correct"]
        for p, r in report["naive"].items():
            r["flip_rate_vs_p3"] = flip_rate(base, r["correct"])
        print("flip rate vs p=3:", {p: r["flip_rate_vs_p3"] for p, r in report["naive"].items()})
    (HERE / f"{out_name}.json").write_text(json.dumps(report, indent=1))
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
