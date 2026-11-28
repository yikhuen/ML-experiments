"""Calibration of the overthinking mitigations on problems that are NOT the evaluation set.

Stages (first CLI arg):
  cycle    one multi-exit run at P=24 per cycle-scheme variant on the calibration seeds; because exit k of a
           P=24 run is exactly what a P=3(k+1) run would exit with, a single run yields the whole depth curve
           for every exit rule (decoded offline from the recorded per-exit answer-token log-probs).
  pass     real runs of the generic per-pass variants (damped carry, norm clamp, per-pass halting, gate scaling).
  holdout  real runs of the selected defaults (and naive) on held-out seeds across the evaluation pass grid.

Usage: python experiments/loop-ink-04/calibrate.py <stage>
Writes experiments/loop-ink-04/calib_<stage>.json
"""

from __future__ import annotations

import json
import sys
import time

import torch

from calib_common import CALIB_SEEDS, HERE, HOLDOUT_SEEDS, flip_rate, load, loop_engine, make_items, score

P_MAX = 24
CYCLE_VARIANTS = {
    "undamped": {},
    "alpha0.5": {"cycle_alpha": 0.5},
    "alpha0.25": {"cycle_alpha": 0.25},
    "norm_band": {"cycle_norm_band": (0.95, 1.05)},
    "reject0.15": {"cycle_reject": 0.15},
    "reject0.25": {"cycle_reject": 0.25},
    "alpha0.5+reject0.15": {"cycle_alpha": 0.5, "cycle_reject": 0.15},
    "alpha0.5+band": {"cycle_alpha": 0.5, "cycle_norm_band": (0.95, 1.05)},
}
PASS_VARIANTS = {
    "damp0.5": {"scheme": "pass", "damp_alpha": 0.5},
    "damp0.25": {"scheme": "pass", "damp_alpha": 0.25},
    "norm_band": {"scheme": "pass", "norm_band": (0.95, 1.05)},
    "gate0.5": {"scheme": "pass", "gate_scale": 0.5},
    "halt_eps0.05": {"scheme": "pass", "halt": True, "halt_eps": 0.05},
    "halt_growth": {"scheme": "pass", "halt": True, "halt_eps": 0.05, "halt_growth_tol": 0.0},
    "damp0.5+halt_growth": {"scheme": "pass", "damp_alpha": 0.5, "halt": True, "halt_eps": 0.05,
                            "halt_growth_tol": 0.0},
}
OFFLINE_RULES = ("last", "mean_logprob", "mean_prob", "conf", "agree", "agree_else_first")


def offline_decode(logps: torch.Tensor, rule: str) -> torch.Tensor:
    """logps: [K, N, C] per-exit log-probs over candidate answer tokens. Returns predicted candidate index [N]."""
    K, N, _ = logps.shape
    if rule == "last" or K == 1:
        return logps[-1].argmax(-1)
    if rule == "mean_logprob":
        return logps.mean(0).argmax(-1)
    if rule == "mean_prob":
        return logps.exp().mean(0).argmax(-1)
    if rule == "conf":
        best = logps.max(-1).values.argmax(0)
        return logps[best, torch.arange(N)].argmax(-1)
    top = logps.argmax(-1)
    fallback = logps.mean(0).argmax(-1) if rule == "agree" else top[0]
    out, done = fallback.clone(), torch.zeros(N, dtype=torch.bool)
    for e in range(1, K):
        hit = ~done & (top[e] == top[e - 1])
        out = torch.where(hit, top[e], out)
        done |= hit
    return out


def by_hops(items, correct) -> dict:
    acc: dict[int, list[int]] = {}
    for it, c in zip(items, correct):
        acc.setdefault(it["hops"], []).append(int(c))
    return {str(h): round(sum(v) / len(v), 4) for h, v in sorted(acc.items())}


@torch.no_grad()
def stage_cycle(model, tok) -> dict:
    items = make_items(CALIB_SEEDS)
    cand_tokens = [f"{i:02d}" for i in range(1, 45)]
    cand_ids = []
    for c in cand_tokens:
        ids = tok.encode(c, add_special_tokens=False)
        assert len(ids) == 1, (c, ids)
        cand_ids.append(ids[0])
    n_id = tok.encode("N", add_special_tokens=False)
    assert len(n_id) == 1
    answers = torch.tensor([int(it["answer"][1:]) - 1 for it in items])
    report = {"seeds": list(CALIB_SEEDS), "n_items": len(items), "p_max": P_MAX, "variants": {}}
    base_correct = None
    for name, overrides in CYCLE_VARIANTS.items():
        rec = loop_engine.PassRecorder(P_MAX)
        rec.cand_ids = torch.tensor(cand_ids, device="cuda")
        out = loop_engine.run_looped_batch(
            model, tok, items, num_passes=P_MAX, mitigated=True,
            overrides={**overrides, "exit_rule": "mean_logprob"}, recorder=rec,
        )
        K = P_MAX // 3
        logps = torch.zeros(K, len(items), len(cand_ids))
        first_is_n = torch.zeros(K, len(items), dtype=torch.bool)
        for idxs, steps_lp, steps_top in zip(out["group_order"], rec.exit_logps, rec.exit_top1):
            first_is_n[:, idxs] = steps_top[0] == n_id[0]
            logps[:, idxs] = steps_lp[1].float()  # step 1 = the two-digit answer token
        # candidate-restricted distributions
        logps = torch.log_softmax(logps, dim=-1)
        res = {"overrides": {k: v for k, v in overrides.items()}, "first_token_is_N_frac": round(float(first_is_n.float().mean()), 4),
               "norm_stats": out["norm_stats"], "rules": {}}
        for rule in OFFLINE_RULES:
            curve = {}
            for k in range(1, K + 1):
                pred = offline_decode(logps[:k], rule)
                correct = (pred == answers).tolist()
                if name == "undamped" and rule == "last" and k == 1:
                    base_correct = correct
                curve[str(3 * k)] = {
                    "acc": round(sum(correct) / len(correct), 4),
                    "acc_by_hops": by_hops(items, correct),
                    "flip_rate_vs_p3": flip_rate(base_correct, correct),
                }
            res["rules"][rule] = curve
        report["variants"][name] = res
        print(f"== {name} {overrides}  t={out['norm_stats']['seconds']}s  first-token-N={res['first_token_is_N_frac']}")
        print("   cycle_update_last   ", out["norm_stats"].get("cycle_update_last"))
        print("   cycle_cos_first_last", out["norm_stats"].get("cycle_cos_first_last"))
        print("   state-halt frac(last/all)", out["norm_stats"].get("frac_state_halted_early_last"),
              out["norm_stats"].get("frac_state_halted_early_all"))
        for rule in OFFLINE_RULES:
            c = res["rules"][rule]
            print(f"   {rule:17s} acc " + " ".join(f"{p}:{v['acc']:.3f}" for p, v in c.items()))
            print(f"   {'':17s} flip " + " ".join(f"{p}:{v['flip_rate_vs_p3']:.2f}" for p, v in c.items()))
        (HERE / "calib_cycle.json").write_text(json.dumps(report, indent=1))
    return report


@torch.no_grad()
def stage_pass(model, tok) -> dict:
    items = make_items(CALIB_SEEDS)
    report = {"seeds": list(CALIB_SEEDS), "n_items": len(items), "variants": {}}
    base = score(items, loop_engine.run_looped_batch(model, tok, items, 3, False)["predictions"])
    report["naive_p3"] = base
    print("naive p=3 acc", base["acc"])
    for name, overrides in PASS_VARIANTS.items():
        res = {}
        for p in (4, 6, 9, 12, 16):
            out = loop_engine.run_looped_batch(model, tok, items, p, True, overrides=overrides)
            sc = score(items, out["predictions"])
            ns = out["norm_stats"]
            res[str(p)] = {"acc": sc["acc"], "acc_by_hops": sc["acc_by_hops"],
                           "flip_rate_vs_p3": flip_rate(base["correct"], sc["correct"]),
                           "mean_state_halt_pass_last": ns.get("mean_state_halt_pass_last"),
                           "exit_norm_last": ns.get("exit_norm_last"), "sample_preds": out["predictions"][:6]}
        report["variants"][name] = {"overrides": overrides, "results": res}
        print(f"== pass/{name}: " + " ".join(
            f"p{p}: acc={r['acc']:.3f} flip={r['flip_rate_vs_p3']:.2f} halt@{r['mean_state_halt_pass_last']}"
            for p, r in res.items()), flush=True)
        (HERE / "calib_pass.json").write_text(json.dumps(report, indent=1))
    return report


@torch.no_grad()
def stage_holdout(model, tok) -> dict:
    items = make_items(HOLDOUT_SEEDS)
    grid = (1, 3, 6, 9, 12, 16, 24)
    report = {"seeds": list(HOLDOUT_SEEDS), "n_items": len(items), "mitigation_defaults": loop_engine.MITIGATION_DEFAULTS}
    for mode in ("naive", "mitigated"):
        report[mode] = {}
        base = None
        for p in grid:
            out = loop_engine.run_looped_batch(model, tok, items, p, mitigated=(mode == "mitigated"))
            sc = score(items, out["predictions"])
            if p == 3:
                base = sc["correct"]
            report[mode][str(p)] = {**sc, "norm_stats": out["norm_stats"], "sample_preds": out["predictions"][:6]}
        for p in grid:
            report[mode][str(p)]["flip_rate_vs_p3"] = flip_rate(base, report[mode][str(p)]["correct"])
        print(f"== holdout {mode}: " + " ".join(
            f"p{p}: acc={r['acc']:.3f} flip={r['flip_rate_vs_p3']:.2f}" for p, r in report[mode].items()), flush=True)
        for p in grid:
            print(f"     p{p} by_hops={report[mode][str(p)]['acc_by_hops']} "
                  f"logit_halt={report[mode][str(p)]['norm_stats'].get('logit_halt_pass_hist')}")
        (HERE / "calib_holdout.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    stage = sys.argv[1]
    t0 = time.time()
    model, tok = load()
    {"cycle": stage_cycle, "pass": stage_pass, "holdout": stage_holdout}[stage](model, tok)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
