"""Calibration: measure the naive per-pass dynamics of Inkling-2-Mini's recurrent core, then
sweep the mitigation constants on a held-out-ish subset.

Run on H100 via:
    python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/loop-ink-03 && python calibrate.py"
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import loop_engine  # registers the AutoModelForCausalLM shim on import
from eval_loops import MODEL_ID, extract_node, make_multihop_benchmark

STAGE = sys.argv[1] if len(sys.argv) > 1 else "diag"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    return tok, model


def score(items, preds):
    ok = [extract_node(p) == it["answer"] for it, p in zip(items, preds)]
    by = {}
    for it, o in zip(items, ok):
        by.setdefault(it["hops"], []).append(int(o))
    return (
        sum(ok) / len(ok),
        {h: round(sum(v) / len(v), 3) for h, v in sorted(by.items())},
        ok,
    )


def main() -> None:
    items = make_multihop_benchmark()
    tok, model = load()
    out: dict = {"stage": STAGE}

    if STAGE == "diag":
        # Naive dynamics across depth, on all 32 items, to calibrate the halting threshold and
        # see where the overthinking collapse sets in.
        grid = [1, 3, 6, 9, 12, 16, 24]
        rows = {}
        base_ok = None
        for p in grid:
            t0 = time.time()
            res = loop_engine.run_looped_batch(model, tok, items, num_passes=p, mitigated=False)
            acc, by, ok = score(items, res["predictions"])
            if p == 3:
                base_ok = ok
            flip = (
                sum(1 for a, b in zip(base_ok, ok) if a and not b) / max(sum(base_ok), 1)
                if base_ok is not None
                else None
            )
            ns = res["norm_stats"]
            rows[p] = {
                "acc": round(acc, 4),
                "by_hops": by,
                "secs": round(time.time() - t0, 1),
                "flip_from_p3": round(flip, 4) if flip is not None else None,
                "norm_by_pass": ns["hidden_norm_by_pass"],
                "cos_by_pass": ns["cos_prev_pass_by_pass"],
                "norm_growth_ratio": ns.get("norm_growth_ratio"),
                "oscillation_index": ns.get("oscillation_index"),
                "cos_decrease_rate": ns.get("cos_decrease_rate"),
            }
            print(
                f"[naive p={p:2d}] {rows[p]['secs']:6.1f}s acc={acc:.3f} {by} "
                f"growth={ns.get('norm_growth_ratio')} osc={ns.get('oscillation_index')} "
                f"flip={rows[p]['flip_from_p3']}",
                flush=True,
            )
            print(f"    norms={ns['hidden_norm_by_pass']}", flush=True)
            print(f"    cos  ={ns['cos_prev_pass_by_pass']}", flush=True)
            print("    sample:", [x[:14] for x in res["predictions"][:5]], flush=True)
        out["naive"] = rows

    elif STAGE == "sweep":
        # Sweep mitigation constants at the depths where naive collapses.
        cfgs = {
            "damp0.5_clamp_cap1.05_tau.995": {},
            "damp1.0_clamp_cap1.05_tau.995": {"damp_alpha": 1.0},
            "damp0.5_clamp_nocap_tau.995": {"norm_cap_kappa": None},
            "damp0.0_clamp_cap1.05_tau.995": {"damp_alpha": 0.0},
            "damp0.5_noclamp_cap1.05_tau.995": {"carry_clamp": False},
            "damp0.5_clamp_cap1.05_tau.97": {"halt_cos_tau": 0.97},
            "damp0.5_clamp_cap1.00_tau.995": {"norm_cap_kappa": 1.0},
            "damp1.5_clamp_cap1.02_tau.98": {
                "damp_alpha": 1.5,
                "norm_cap_kappa": 1.02,
                "halt_cos_tau": 0.98,
            },
        }
        rows = {}
        for name, cfg in cfgs.items():
            rows[name] = {}
            for p in (3, 12, 16):
                t0 = time.time()
                res = loop_engine.run_looped_batch(
                    model, tok, items, num_passes=p, mitigated=True, mitigation_cfg=cfg
                )
                acc, by, ok = score(items, res["predictions"])
                ns = res["norm_stats"]
                rows[name][p] = {
                    "acc": round(acc, 4),
                    "by_hops": by,
                    "secs": round(time.time() - t0, 1),
                    "growth": ns.get("norm_growth_ratio"),
                    "halt_frac": ns.get("halt_fraction"),
                    "halt_pass_mean": ns.get("halt_pass_mean"),
                    "ok": ok,
                }
                print(
                    f"[{name} p={p:2d}] acc={acc:.3f} {by} growth={ns.get('norm_growth_ratio')} "
                    f"halt={ns.get('halt_fraction')}@{ns.get('halt_pass_mean')} "
                    f"{rows[name][p]['secs']:.0f}s",
                    flush=True,
                )
        out["sweep"] = rows

    elif STAGE == "robust":
        # n=32 gives a 95% CI half-width of ~0.14, so the headline comparison is re-run on extra
        # benchmark seeds (same generator, different problems) to check it is not sampling noise.
        extra = []
        for seed in (7, 1234, 99991):
            extra += make_multihop_benchmark(seed=seed)
        print(f"robustness set: {len(extra)} extra items", flush=True)
        best = json.loads(Path("best_cfg.json").read_text()) if Path("best_cfg.json").exists() else {}
        print("using mitigation cfg:", best, flush=True)
        rows = {}
        per_item = {}
        for tag, p, mit in (
            ("naive_p3", 3, False),
            ("naive_p16", 16, False),
            ("mitigated_p3", 3, True),
            ("mitigated_p16", 16, True),
        ):
            t0 = time.time()
            res = loop_engine.run_looped_batch(
                model, tok, extra, num_passes=p, mitigated=mit, mitigation_cfg=best if mit else None
            )
            acc, by, ok = score(extra, res["predictions"])
            per_item[tag] = ok
            rows[tag] = {
                "acc": round(acc, 4),
                "by_hops": by,
                "n": len(extra),
                "secs": round(time.time() - t0, 1),
                "norm_growth_ratio": res["norm_stats"].get("norm_growth_ratio"),
            }
            print(f"[{tag}] acc={acc:.4f} n={len(extra)} {by} {rows[tag]['secs']:.0f}s", flush=True)
        # Paired flip accounting on the robustness set.
        for mode in ("naive", "mitigated"):
            base, deep = per_item[f"{mode}_p3"], per_item[f"{mode}_p16"]
            nb = sum(base)
            rows[f"{mode}_flip_p3_to_p16"] = round(
                sum(1 for a, b in zip(base, deep) if a and not b) / max(nb, 1), 4
            )
            rows[f"{mode}_rescued_p3_to_p16"] = round(
                sum(1 for a, b in zip(base, deep) if not a and b) / max(len(base) - nb, 1), 4
            )
        print(json.dumps({k: v for k, v in rows.items() if not isinstance(v, dict)}, indent=2), flush=True)
        out["robust"] = rows

    Path(f"calib_{STAGE}.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
