"""Decisive test of the period-3 hypothesis.

Smoke results (runlogs/smoke-8item.md) showed the weight-tied core's per-pass norms and cosines
grouping into clean triplets, matching the trained `num_passes=3`. If the core really runs a
period-3 limit cycle, then readout is only phase-aligned with training when `p % 3 == 0`, and
accuracy should depend on `p mod 3` far more than on `p` itself.

This sweeps every depth 1..18 on a fixed subset and reports accuracy grouped by `p mod 3`, plus
the lag-1 and lag-3 cosine traces of the answer-position state.

    python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-03 && python -u phase_probe.py"
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import loop_engine
from eval_loops import MODEL_ID, extract_node, make_multihop_benchmark

DEPTHS = list(range(1, 19))
N_PER_BUCKET = 4  # 4 items from each of the 4 hop buckets = 16 items


def main() -> None:
    items = make_multihop_benchmark()
    sub = []
    for b in range(4):  # buckets are 8 consecutive items each (hops 4, 8, 12, 16)
        sub += items[b * 8 : b * 8 + N_PER_BUCKET]
    print(f"subset: {len(sub)} items, hops={[i['hops'] for i in sub]}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    # Keep generations short; we only need the node id.
    loop_engine.MAX_NEW_TOKENS = 4

    rows = {}
    for p in DEPTHS:
        t0 = time.time()
        res = loop_engine.run_looped_batch(model, tok, sub, num_passes=p, mitigated=False)
        ok = [extract_node(pr) == it["answer"] for it, pr in zip(sub, res["predictions"])]
        acc = sum(ok) / len(ok)
        ns = res["norm_stats"]
        rows[p] = {
            "acc": round(acc, 4),
            "p_mod_3": p % 3,
            "ok": ok,
            "secs": round(time.time() - t0, 1),
            "norm_by_pass": ns["hidden_norm_by_pass"],
            "cos_lag1": ns["cos_prev_pass_by_pass"],
            "norm_growth_ratio": ns.get("norm_growth_ratio"),
        }
        print(
            f"[p={p:2d}  p%3={p % 3}] acc={acc:.4f}  ({rows[p]['secs']:4.1f}s)  "
            f"growth={ns.get('norm_growth_ratio')}",
            flush=True,
        )

    # --- accuracy grouped by phase ---
    print("\n=== accuracy by p mod 3 (depths 1..18) ===", flush=True)
    by_phase = {0: [], 1: [], 2: []}
    for p, r in rows.items():
        by_phase[p % 3].append(r["acc"])
    for ph in (0, 1, 2):
        v = by_phase[ph]
        print(
            f"  p%3=={ph}: n={len(v):2d} mean_acc={statistics.fmean(v):.4f} "
            f"accs={[round(x, 3) for x in v]}",
            flush=True,
        )

    # --- lag-k cosine structure from the deepest run ---
    print("\n=== cycle structure: lag-1 vs lag-3 cosine (depth 18, mean over items) ===", flush=True)
    res18 = loop_engine.run_looped_batch(model, tok, sub, num_passes=18, mitigated=False)
    trajs = res18["trajectories"]
    print(f"  trajectories captured: {len(trajs)} (expect >= {len(sub)})", flush=True)
    lag_stats = {}
    for lag in (1, 2, 3, 4, 6):
        per_t = {}
        for traj in trajs:
            if len(traj) < 18:
                continue
            for t in range(lag, len(traj)):
                c = float(F.cosine_similarity(traj[t], traj[t - lag], dim=-1))
                per_t.setdefault(t + 1, []).append(c)
        lag_stats[lag] = {str(t): round(statistics.fmean(v), 4) for t, v in sorted(per_t.items())}
        tail = [v for t, v in sorted(per_t.items()) if t >= 10]
        print(
            f"  lag={lag}: mean cos over passes>=10 = "
            f"{statistics.fmean([statistics.fmean(x) for x in tail]):.4f}",
            flush=True,
        )
        print(f"      {lag_stats[lag]}", flush=True)

    out = {
        "depths": DEPTHS,
        "n_items": len(sub),
        "rows": rows,
        "acc_by_phase": {str(k): v for k, v in by_phase.items()},
        "lag_cosines": lag_stats,
    }
    Path("phase_probe.json").write_text(json.dumps(out, indent=2, default=str))
    print("\nwrote phase_probe.json", flush=True)


if __name__ == "__main__":
    main()
