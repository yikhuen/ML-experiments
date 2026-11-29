"""Unit-test verification for the GAR advantage estimator and the GRS reward.

Runs on the h100x8 worker (needs `torch` + `verl`; no GPU and no model load
required, so it costs seconds). Emits a JSON report that
`train_verl_mimo.py --collect` folds into `metrics.json` under
`gar_unit_tests`, so the committed metrics carry proof that the estimator does
what the writeup claims.

The two load-bearing tests are:

  * ``grpo_limit_exact`` -- GAR at sharpness -> 0 reproduces verl's own
    ``compute_grpo_outcome_advantage`` to within 1e-5. This is what licenses the
    claim that GAR is a strict generalisation of GRPO and that any measured
    difference comes from reshaping, not from an unrelated reimplementation.

  * ``grs_breaks_binary_plateau`` -- on an all-passing group, a binary reward
    yields an identically-zero advantage (no gradient) while the GRS composite
    reward yields a non-zero one. This is the precise mechanism the experiment
    is testing, asserted directly rather than inferred from the learning curve.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mimo_envs  # noqa: E402
import mimo_gar  # noqa: E402  (registers the estimator)
from verl.trainer.ppo import core_algos  # noqa: E402

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append({"test": name, "passed": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def _mk(scores: list[float], resp_len: int = 4, uids: list | None = None):
    """Build (token_level_rewards, response_mask, index) like verl passes them."""
    n = len(scores)
    tlr = torch.zeros(n, resp_len, dtype=torch.float32)
    tlr[:, -1] = torch.tensor(scores, dtype=torch.float32)  # outcome on last token
    mask = torch.ones(n, resp_len, dtype=torch.float32)
    idx = np.array(uids if uids is not None else [0] * n, dtype=object)
    return tlr, mask, idx


# ---------------------------------------------------------------- 1. zero mean
def test_zero_mean() -> None:
    worst = 0.0
    for sharpness in [0.0, 0.25, 1.0, 2.0, 5.0, 20.0]:
        for scores in ([0, 1, 0, 1], [0.1, 0.9, 0.5, 0.33, 0.7], [0, 0, 0, 1], [1, 1, 1, 0.4]):
            r = torch.tensor(scores, dtype=torch.float32)
            a = mimo_gar.gar_reshape(r, sharpness)
            worst = max(worst, abs(float(a.sum())))
    check("zero_mean_all_sharpness", worst < 1e-4, f"max|sum(A)|={worst:.3e}")


# ------------------------------------------- 2. GRPO limit (the key guarantee)
def test_grpo_limit_exact() -> None:
    cases = [
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.2, 0.9, 0.55, 0.31, 0.77, 0.48, 0.9, 0.12],
        [0.5, 0.5, 0.5, 0.9],
    ]
    worst = 0.0
    for scores in cases:
        tlr, mask, idx = _mk(scores)
        grpo_a, _ = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=tlr, response_mask=mask, index=idx,
            norm_adv_by_std_in_grpo=True,
        )
        # sharpness = 0 is GAR's exact tau -> inf (GRPO) branch
        os.environ["MIMO_GAR_SHARPNESS"] = "0.0"
        gar_a, _ = mimo_gar.compute_mimo_gar_advantage(
            token_level_rewards=tlr, response_mask=mask, index=idx,
            norm_adv_by_std_in_grpo=True,
        )
        worst = max(worst, float((grpo_a - gar_a).abs().max()))
    check("grpo_limit_exact", worst < 1e-5, f"max|GAR(s=0)-GRPO|={worst:.3e}")


def test_grpo_limit_asymptotic() -> None:
    """Small but NON-zero sharpness should also converge to GRPO."""
    scores = [0.2, 0.9, 0.55, 0.31, 0.77, 0.48, 0.9, 0.12]
    tlr, mask, idx = _mk(scores)
    grpo_a, _ = core_algos.compute_grpo_outcome_advantage(
        token_level_rewards=tlr, response_mask=mask, index=idx, norm_adv_by_std_in_grpo=True,
    )
    r = torch.tensor(scores, dtype=torch.float32)
    errs = []
    for sharpness in [1.0, 0.1, 0.01, 1e-3]:
        a = mimo_gar.gar_reshape(r, sharpness)
        errs.append(float((a - grpo_a[:, -1]).abs().max()))
    # error must shrink monotonically as sharpness -> 0
    mono = all(errs[i + 1] <= errs[i] + 1e-9 for i in range(len(errs) - 1))
    check("grpo_limit_asymptotic", mono and errs[-1] < 1e-3, f"errs={[f'{e:.2e}' for e in errs]}")


# ------------------------------------------------------- 3. best-of-n limit
def test_bestofn_limit() -> None:
    scores = [0.1, 0.4, 0.95, 0.3]
    r = torch.tensor(scores, dtype=torch.float32)
    best = int(np.argmax(scores))
    fracs = []
    for sharpness in [1.0, 5.0, 20.0, 100.0]:
        a = mimo_gar.gar_reshape(r, sharpness)
        pos = a.clamp(min=0)
        fracs.append(float(pos[best] / (pos.sum() + 1e-9)))
    mono = all(fracs[i + 1] >= fracs[i] - 1e-6 for i in range(len(fracs) - 1))
    check(
        "bestofn_limit_concentration",
        mono and fracs[-1] > 0.99,
        f"argmax share of positive advantage: {[f'{f:.3f}' for f in fracs]}",
    )


# --------------------------------------------- 4. unanimous groups -> no grad
def test_unanimous_zero() -> None:
    bad = []
    for scores in ([0, 0, 0, 0], [1, 1, 1, 1], [0.6, 0.6, 0.6]):
        for sharpness in [0.0, 1.0, 2.0, 50.0]:
            a = mimo_gar.gar_reshape(torch.tensor(scores, dtype=torch.float32), sharpness)
            if float(a.abs().max()) != 0.0:
                bad.append((scores, sharpness, float(a.abs().max())))
    check("unanimous_group_zero_advantage", not bad, f"violations={bad[:3]}")


def test_singleton_zero() -> None:
    a = mimo_gar.gar_reshape(torch.tensor([0.7]), 2.0)
    check("singleton_group_zero_advantage", float(a.abs().max()) == 0.0, f"A={a.tolist()}")


# ------------------------- 5. THE mechanism: GRS breaks the binary plateau
def test_grs_breaks_binary_plateau() -> None:
    """An all-passing group: binary reward gives zero gradient, GRS does not."""
    # 4 rollouts that all PASS, but differ in craftsmanship / verbosity.
    binary = [1.0, 1.0, 1.0, 1.0]
    # r_grs = R_test * S_sol * S_beh -- all correct, but varying quality.
    grs = [1.0 * 1.0 * 1.0, 1.0 * 1.0 * 0.70, 1.0 * 0.45 * 1.0, 1.0 * 0.80 * 0.85]

    a_bin = mimo_gar.gar_reshape(torch.tensor(binary), 2.0)
    a_grs = mimo_gar.gar_reshape(torch.tensor(grs), 2.0)

    bin_dead = float(a_bin.abs().max()) == 0.0
    grs_alive = float(a_grs.abs().max()) > 0.1
    # and it must prefer the cleanest/most concise solution
    prefers_best = int(torch.argmax(a_grs)) == int(np.argmax(grs))
    check(
        "grs_breaks_binary_plateau",
        bin_dead and grs_alive and prefers_best,
        f"binary_adv_absmax={float(a_bin.abs().max()):.3f} (dead) "
        f"grs_adv_absmax={float(a_grs.abs().max()):.3f} argmax_ok={prefers_best}",
    )


def test_grs_reward_ordering() -> None:
    """GRS must rank a clean passing solution above a bloated passing one, and
    must rank ANY passing solution above every failing one."""
    import mimo_reward

    _train, _val = mimo_envs.get_splits()
    task = _train[0]  # longest_k_distinct

    clean = "```python\ndef longest_k_distinct(s, k):\n" \
            "    if k <= 0 or not s:\n        return 0\n" \
            "    from collections import defaultdict\n    c = defaultdict(int)\n" \
            "    best = l = 0\n    for r, ch in enumerate(s):\n        c[ch] += 1\n" \
            "        while len(c) > k:\n            c[s[l]] -= 1\n" \
            "            if not c[s[l]]:\n                del c[s[l]]\n            l += 1\n" \
            "        best = max(best, r - l + 1)\n    return best\n```"
    bloated = clean[:-3] + "\n" + ("# padding commentary to inflate the response\n" * 120) + "```"
    wrong = "```python\ndef longest_k_distinct(s, k):\n    return 0\n```"

    sc_clean = mimo_reward.compute_score_grs(solution_str=clean, ground_truth=task["task_id"])
    sc_bloat = mimo_reward.compute_score_grs(solution_str=bloated, ground_truth=task["task_id"])
    sc_wrong = mimo_reward.compute_score_grs(solution_str=wrong, ground_truth=task["task_id"])

    bin_clean = mimo_reward.compute_score(solution_str=clean, ground_truth=task["task_id"])
    bin_bloat = mimo_reward.compute_score(solution_str=bloated, ground_truth=task["task_id"])

    ok = (
        sc_clean["score"] > sc_bloat["score"] > sc_wrong["score"]
        and sc_wrong["score"] == 0.0
        and bin_clean["score"] == bin_bloat["score"] == 1.0  # binary cannot tell them apart
    )
    check(
        "grs_reward_ordering",
        ok,
        f"grs clean={sc_clean['score']:.4f} bloated={sc_bloat['score']:.4f} "
        f"wrong={sc_wrong['score']:.4f} | binary clean={bin_clean['score']} "
        f"bloated={bin_bloat['score']} (indistinguishable)",
    )


# ------------------------------------------------ 6. structural correctness
def test_monotonic_in_reward() -> None:
    scores = [0.1, 0.8, 0.3, 0.6, 0.45]
    bad = []
    for sharpness in [0.5, 2.0, 10.0]:
        a = mimo_gar.gar_reshape(torch.tensor(scores), sharpness)
        order_r = np.argsort(scores)
        order_a = np.argsort(a.numpy())
        if not np.array_equal(order_r, order_a):
            bad.append((sharpness, order_r.tolist(), order_a.tolist()))
    check("advantage_monotonic_in_reward", not bad, f"violations={bad}")


def test_multi_group_independence() -> None:
    """Groups must be reshaped independently; group B must not shift group A."""
    scores_a = [0.0, 1.0, 0.0, 1.0]
    tlr1, mask1, idx1 = _mk(scores_a, uids=["A"] * 4)
    os.environ["MIMO_GAR_SHARPNESS"] = "2.0"
    a_alone, _ = mimo_gar.compute_mimo_gar_advantage(
        token_level_rewards=tlr1, response_mask=mask1, index=idx1,
    )
    tlr2, mask2, idx2 = _mk(scores_a + [0.3, 0.9, 0.5, 0.7], uids=["A"] * 4 + ["B"] * 4)
    a_joint, _ = mimo_gar.compute_mimo_gar_advantage(
        token_level_rewards=tlr2, response_mask=mask2, index=idx2,
    )
    delta = float((a_alone - a_joint[:4]).abs().max())
    check("multi_group_independence", delta < 1e-6, f"max drift on group A = {delta:.3e}")


def test_response_mask_respected() -> None:
    tlr, mask, idx = _mk([0.0, 1.0, 0.5, 0.2], resp_len=6)
    mask[:, 4:] = 0.0  # right-pad
    os.environ["MIMO_GAR_SHARPNESS"] = "2.0"
    a, _ = mimo_gar.compute_mimo_gar_advantage(
        token_level_rewards=tlr, response_mask=mask, index=idx,
    )
    check(
        "response_mask_respected",
        float(a[:, 4:].abs().max()) == 0.0 and float(a[:, :4].abs().max()) > 0.0,
        f"padded_absmax={float(a[:, 4:].abs().max()):.3e} live_absmax={float(a[:, :4].abs().max()):.3f}",
    )


def test_numerical_stability() -> None:
    """Large rewards x high sharpness must not overflow the softmax."""
    bad = []
    for scores in ([0.0, 1e3, 5e2], [-1e3, 1e3], [1e-9, 2e-9]):
        a = mimo_gar.gar_reshape(torch.tensor(scores, dtype=torch.float32), 50.0)
        if not bool(torch.isfinite(a).all()):
            bad.append(scores)
    check("numerical_stability_no_nan_inf", not bad, f"non-finite for {bad}")


def test_registered_in_verl() -> None:
    fn = core_algos.get_adv_estimator_fn("mimo_gar")
    check(
        "registered_in_verl_registry",
        fn is mimo_gar.compute_mimo_gar_advantage,
        "algorithm.adv_estimator=mimo_gar resolves through verl's registry",
    )


def main() -> int:
    for t in [
        test_registered_in_verl,
        test_zero_mean,
        test_grpo_limit_exact,
        test_grpo_limit_asymptotic,
        test_bestofn_limit,
        test_unanimous_zero,
        test_singleton_zero,
        test_grs_breaks_binary_plateau,
        test_grs_reward_ordering,
        test_monotonic_in_reward,
        test_multi_group_independence,
        test_response_mask_respected,
        test_numerical_stability,
    ]:
        try:
            t()
        except Exception as e:
            import traceback

            traceback.print_exc()
            check(t.__name__, False, f"EXCEPTION {type(e).__name__}: {e}")

    n_pass = sum(1 for r in RESULTS if r["passed"])
    report = {
        "n_tests": len(RESULTS),
        "n_passed": n_pass,
        "all_passed": n_pass == len(RESULTS),
        "tests": RESULTS,
    }
    out = os.environ.get("GAR_TEST_OUT", str(HERE / "gar_unit_tests.json"))
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n===== GAR UNIT TEST REPORT =====")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
