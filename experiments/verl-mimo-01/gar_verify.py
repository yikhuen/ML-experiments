"""Structured verification of the GRS/GAR core, for `metrics.json`.

Three products, all CPU-only and dependency-free apart from pytest:

1. **Unit-test verification** -- runs `test_grs_gar.py` and records a per-test pass/fail table,
   so `metrics.json` carries the evidence rather than a claim that tests were run.
2. **Randomized invariant audit** -- hammers `gar_advantages` with pseudo-random groups and
   measures the worst observed violation of the three properties the paper's Eq. (3) asserts:
   sum preservation over the passing set `P`, failed trajectories left unaltered (up to the
   final common recentering), and zero-mean output.
3. **GAR sharpness sweep** -- `f_min` is the one free GAR hyperparameter, and its effect is a
   property of Eq. (3) alone, not of the policy: it sets how steeply credit tilts from the
   worst-ranked pass to the best. Sweeping it offline on realistic group shapes is how `f_min`
   is chosen for the training runs (a sweep of full 122B runs does not fit the compute budget),
   so the numbers behind that choice are recorded here instead of asserted.

Run: `python experiments/verl-mimo-01/gar_verify.py --out gar_verification.json`
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mimo_grs_gar import (  # noqa: E402
    gar_advantages,
    grs_reward,
    quality_factors,
)

# Craftsmanship scores live in these ranges (see mimo_envs.score_craftsmanship:
# S_sol in (0.4, 1.0], S_beh in (0.5, 1.0]), so the synthetic groups below stay realistic.
S_SOL_RANGE = (0.45, 1.0)
S_BEH_RANGE = (0.55, 1.0)


# ---------------------------------------------------------------------------------------
# 1. Unit tests
# ---------------------------------------------------------------------------------------
def run_unit_tests() -> dict:
    """Run test_grs_gar.py and return a per-test outcome table."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(HERE / "test_grs_gar.py"), "-v", "--no-header", "-p",
         "no:cacheprovider"],
        capture_output=True,
        text=True,
    )
    tests: list[dict] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if "::" not in line:
            continue
        name = line.split("::", 1)[1].split(" ")[0]
        for status in ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL"):
            if f" {status}" in line or line.endswith(status):
                tests.append({"test": name, "status": status})
                break
    passed = sum(1 for t in tests if t["status"] == "PASSED")
    return {
        "command": "pytest experiments/verl-mimo-01/test_grs_gar.py -v",
        "returncode": proc.returncode,
        "n_tests": len(tests),
        "n_passed": passed,
        "n_failed": len(tests) - passed,
        "all_passed": proc.returncode == 0 and len(tests) > 0 and passed == len(tests),
        "wall_s": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "tail": "\n".join((proc.stdout or "").splitlines()[-3:]),
    }


# ---------------------------------------------------------------------------------------
# 2. Randomized invariant audit
# ---------------------------------------------------------------------------------------
def _random_group(rng: random.Random, n: int, p_pass: float, p_hack: float) -> dict:
    r_test, is_hack, quality, grs = [], [], [], []
    for _ in range(n):
        hack = rng.random() < p_hack
        passed = rng.random() < p_pass
        s_sol = rng.uniform(*S_SOL_RANGE)
        s_beh = rng.uniform(*S_BEH_RANGE)
        r_test.append(1.0 if passed else 0.0)
        is_hack.append(hack)
        quality.append(s_sol * s_beh)
        grs.append(grs_reward(1.0 if passed else 0.0, s_sol, s_beh, hack))
    return {"r_test": r_test, "is_hack": is_hack, "quality": quality, "grs": grs}


def audit_invariants(n_groups: int = 4000, seed: int = 20261129) -> dict:
    """Measure the worst violation of Eq. (3)'s three asserted properties."""
    rng = random.Random(seed)
    worst = {
        "sum_drift_over_P": 0.0,
        "failed_traj_delta": 0.0,
        "output_mean_abs": 0.0,
    }
    n_applied = n_skipped = n_capped = 0
    skips: dict[str, int] = {}
    cases_checked = 0

    for _ in range(n_groups):
        n = rng.choice([2, 4, 6, 8, 12, 16])
        p_pass = rng.choice([0.0, 0.15, 0.4, 0.6, 0.85, 1.0])
        p_hack = rng.choice([0.0, 0.0, 0.05, 0.25])
        base = rng.choice(["binary", "grs"])
        f_min = rng.choice([0.05, 0.25, 0.5, 0.75, 1.0])
        g = _random_group(rng, n, p_pass, p_hack)
        rewards = None if base == "binary" else g["grs"]

        # No recentering: isolates Eq. (3)'s own invariants from the final common shift.
        adv, st = gar_advantages(
            g["r_test"], g["is_hack"], g["quality"], rewards=rewards,
            f_min=f_min, recenter=False,
        )
        cases_checked += 1
        if st.applied:
            n_applied += 1
            # (a) sum over P preserved exactly (uncapped update).
            worst["sum_drift_over_P"] = max(
                worst["sum_drift_over_P"], abs(st.sum_after - st.sum_before)
            )
        else:
            n_skipped += 1
            skips[st.skip_reason] = skips.get(st.skip_reason, 0) + 1
        if st.lam_capped:
            n_capped += 1

        # (b) failed trajectories unaltered: recompute the pre-GAR advantages directly.
        eff = [0.0 if h else b for b, h in
               zip(rewards if rewards is not None else g["r_test"], g["is_hack"])]
        r_bar = sum(eff) / n
        plain = [r - r_bar for r in eff]
        passing = [(not h) and t >= 1.0 - 1e-12
                   for t, h in zip(g["r_test"], g["is_hack"])]
        for i in range(n):
            if not passing[i]:
                worst["failed_traj_delta"] = max(
                    worst["failed_traj_delta"], abs(adv[i] - plain[i])
                )

        # (c) with recentering on, the output is zero-mean.
        adv_rc, _ = gar_advantages(
            g["r_test"], g["is_hack"], g["quality"], rewards=rewards,
            f_min=f_min, recenter=True,
        )
        worst["output_mean_abs"] = max(
            worst["output_mean_abs"], abs(sum(adv_rc) / len(adv_rc))
        )

    tol = 1e-9
    return {
        "n_groups": n_groups,
        "seed": seed,
        "cases_checked": cases_checked,
        "groups_redistributed": n_applied,
        "groups_skipped": n_skipped,
        "groups_lambda_capped": n_capped,
        "skip_reasons": skips,
        "tolerance": tol,
        "max_sum_drift_over_P": worst["sum_drift_over_P"],
        "max_failed_trajectory_delta": worst["failed_traj_delta"],
        "max_output_mean_abs": worst["output_mean_abs"],
        "sum_preserved_within_tol": worst["sum_drift_over_P"] < tol,
        "failed_unaltered_within_tol": worst["failed_traj_delta"] < tol,
        "zero_mean_within_tol": worst["output_mean_abs"] < tol,
    }


# ---------------------------------------------------------------------------------------
# 3. GAR sharpness sweep over f_min
# ---------------------------------------------------------------------------------------
def sharpness_sweep(
    f_mins: list[float],
    group_size: int = 8,
    n_groups: int = 3000,
    seed: int = 7,
) -> dict:
    """How steeply `f_min` tilts credit inside the passing set.

    Reported per `f_min`:
      * `factor_ratio_best_worst` -- f_max / f_min over a fully-ranked group: the nominal
        sharpness, `1 / f_min`.
      * `mean_lambda` -- Eq. (3)'s rescale factor, the amount of amplification the sum
        constraint forces back onto the group.
      * `adv_ratio_best_worst` -- the *realized* ratio of the best to the worst passing
        trajectory's advantage after redistribution. This is the quantity that matters for
        learning, and it is `f_max/f_min` only because lambda cancels.
      * `mean_abs_adv_passing` -- scale of the passing advantages, which should stay roughly
        constant: GAR reallocates credit, it does not inflate it.
      * `frac_groups_differentiated` -- share of groups where GAR actually changed anything.
    """
    out = []
    for f_min in f_mins:
        rng = random.Random(seed)
        lams, ratios, scales, applied, drifts = [], [], [], 0, []
        for _ in range(n_groups):
            # A realistic mid-training group: most rollouts pass, a few fail, rare hacks.
            g = _random_group(rng, group_size, p_pass=0.6, p_hack=0.03)
            adv, st = gar_advantages(
                g["r_test"], g["is_hack"], g["quality"], rewards=g["grs"],
                f_min=f_min, recenter=True,
            )
            P = [i for i in range(group_size)
                 if (not g["is_hack"][i]) and g["r_test"][i] >= 1.0]
            if st.applied:
                applied += 1
                lams.append(st.lam)
                drifts.append(abs(st.sum_after - st.sum_before))
                if len(P) >= 2:
                    best = max(P, key=lambda i: g["quality"][i])
                    worst = min(P, key=lambda i: g["quality"][i])
                    # Compare pre-recentering magnitudes via the factors actually used.
                    fb = st.factors[sorted(P).index(best)]
                    fw = st.factors[sorted(P).index(worst)]
                    if fw > 0:
                        ratios.append(fb / fw)
            if P:
                scales.append(statistics.fmean(abs(adv[i]) for i in P))
        out.append({
            "f_min": f_min,
            "factor_ratio_best_worst": round(1.0 / f_min, 4),
            "mean_lambda": round(statistics.fmean(lams), 5) if lams else None,
            "adv_ratio_best_worst": round(statistics.fmean(ratios), 4) if ratios else None,
            "mean_abs_adv_passing": round(statistics.fmean(scales), 5) if scales else None,
            "frac_groups_differentiated": round(applied / n_groups, 4),
            "max_sum_drift": max(drifts) if drifts else 0.0,
        })
    return {
        "group_size": group_size,
        "n_groups_per_setting": n_groups,
        "seed": seed,
        "note": (
            "f_min=1.0 is the identity (uniform factors are an exact no-op by Eq. (3)); "
            "smaller f_min tilts credit harder toward the best-ranked pass. mean_abs_adv_passing "
            "staying flat across f_min is the sum constraint doing its job."
        ),
        "sweep": out,
    }


def group_size_analysis(group_sizes: list[int], n_groups: int = 4000, seed: int = 11) -> dict:
    """What group size buys GRPO/GAR, independent of the policy.

    GRPO's learning signal vanishes for a group whose rollouts all share one outcome
    (`A_i = 0` for every `i`). GAR's signal additionally needs `|P| >= 2` -- a lone pass keeps
    `f = 1` and nothing to redistribute against. Both shares are pure functions of group size
    and pass rate, so they are worth knowing before spending 122B rollouts: this is the
    throughput/signal tradeoff that sets `rollout.n`.
    """
    rows = []
    for n in group_sizes:
        per_rate = []
        for p in (0.2, 0.4, 0.6, 0.8):
            rng = random.Random(seed)
            degenerate = differentiable = 0
            for _ in range(n_groups):
                g = _random_group(rng, n, p_pass=p, p_hack=0.03)
                eff_pass = [(not h) and t >= 1.0
                            for t, h in zip(g["r_test"], g["is_hack"])]
                k = sum(eff_pass)
                if k == 0 or k == n:
                    degenerate += 1
                if k >= 2:
                    differentiable += 1
            per_rate.append({
                "pass_rate": p,
                "frac_groups_no_grpo_signal": round(degenerate / n_groups, 4),
                "frac_groups_gar_can_redistribute": round(differentiable / n_groups, 4),
            })
        rows.append({
            "group_size": n,
            "rollouts_per_prompt": n,
            "by_pass_rate": per_rate,
            "mean_frac_no_grpo_signal": round(
                statistics.fmean(r["frac_groups_no_grpo_signal"] for r in per_rate), 4
            ),
            "mean_frac_gar_usable": round(
                statistics.fmean(r["frac_groups_gar_can_redistribute"] for r in per_rate), 4
            ),
        })
    return {
        "n_groups_per_setting": n_groups,
        "seed": seed,
        "note": (
            "frac_groups_no_grpo_signal = share of groups that are all-pass or all-fail under a "
            "binary reward, where every GRPO advantage is exactly 0. GRS removes the all-pass "
            "half of that (rubric spread still differentiates), which is the point of composing "
            "them. frac_groups_gar_can_redistribute needs |P|>=2."
        ),
        "rows": rows,
    }


def factor_shape_examples() -> list[dict]:
    """Concrete f-vectors, so the sharpness knob is legible rather than abstract."""
    quals = [0.95, 0.90, 0.72, 0.55]
    return [
        {
            "quality_ranked_desc": quals,
            "f_min": f_min,
            "factors_in_quality_order": [
                round(x, 4) for x in quality_factors(quals, f_min=f_min)
            ],
        }
        for f_min in (1.0, 0.75, 0.5, 0.25, 0.05)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "gar_verification.json"))
    ap.add_argument("--quick", action="store_true", help="fewer random groups")
    args = ap.parse_args()

    scale = 400 if args.quick else 4000
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "unit_tests": run_unit_tests(),
        "invariant_audit": audit_invariants(n_groups=scale),
        "sharpness_sweep_f_min": sharpness_sweep(
            [1.0, 0.75, 0.5, 0.35, 0.25, 0.1], n_groups=max(300, scale // 2)
        ),
        "group_size_analysis": group_size_analysis(
            [2, 4, 8, 12, 16], n_groups=max(400, scale)
        ),
        "factor_shape_examples": factor_shape_examples(),
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    ut = report["unit_tests"]
    au = report["invariant_audit"]
    print(f"[gar_verify] unit tests: {ut['n_passed']}/{ut['n_tests']} passed "
          f"(all_passed={ut['all_passed']})")
    print(f"[gar_verify] invariant audit over {au['n_groups']} random groups:")
    print(f"             max |sum_after - sum_before| over P = {au['max_sum_drift_over_P']:.3e} "
          f"-> preserved={au['sum_preserved_within_tol']}")
    print(f"             max failed-trajectory delta        = {au['max_failed_trajectory_delta']:.3e} "
          f"-> unaltered={au['failed_unaltered_within_tol']}")
    print(f"             max |mean(advantages)|             = {au['max_output_mean_abs']:.3e} "
          f"-> zero-mean={au['zero_mean_within_tol']}")
    print("[gar_verify] f_min sharpness sweep:")
    for row in report["sharpness_sweep_f_min"]["sweep"]:
        print(f"             f_min={row['f_min']:<5} lam={row['mean_lambda']} "
              f"adv_ratio_best/worst={row['adv_ratio_best_worst']} "
              f"|adv|_P={row['mean_abs_adv_passing']} "
              f"differentiated={row['frac_groups_differentiated']}")
    print("[gar_verify] group-size signal analysis:")
    for row in report["group_size_analysis"]["rows"]:
        print(f"             n={row['group_size']:<3} no_grpo_signal={row['mean_frac_no_grpo_signal']} "
              f"gar_usable={row['mean_frac_gar_usable']}")
    print(f"[gar_verify] wrote {args.out}")


if __name__ == "__main__":
    main()
