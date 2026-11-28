"""Deterministic unit tests for MiMo-V2.6 GRS / GAR (`mimo_grs_gar.py`).

The two invariants the training loop depends on:

* **GAR preserves the passing-set advantage sum** -- in every branch, including the degenerate
  and ill-conditioned ones. GAR must only ever *redistribute* credit inside a group, never
  change the group's total contribution to the policy gradient.
* **Hack-zeroing leaks nothing** -- a reward-hacking trajectory ends at exactly ``0.0`` and has
  provably zero influence on any other trajectory's advantage.

Run with ``python -m pytest experiments/verl-mimo-01/test_grs_gar.py -q`` (pure Python, no
torch / GPU needed).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimo_grs_gar import (  # noqa: E402
    gar_redistribute,
    gar_redistribute_batch,
    grs_reward,
    grs_synthesize_group,
    normalized_ranks,
    quality_factors,
)

TOL = 1e-9


# ============================================================================================
# GRS -- multiplicative reward synthesis
# ============================================================================================


def test_grs_is_exactly_multiplicative():
    assert grs_reward(1.0, 0.8, 0.5) == pytest.approx(0.4, abs=TOL)
    assert grs_reward(1.0, 1.0, 1.0) == pytest.approx(1.0, abs=TOL)


def test_grs_failing_trajectory_stays_zero_regardless_of_craftsmanship():
    """A wrong answer cannot be rescued by clean, concise code."""
    for s_sol in (0.45, 0.8, 1.0):
        for s_beh in (0.55, 0.9, 1.0):
            assert grs_reward(0.0, s_sol, s_beh) == 0.0


def test_grs_hack_is_hard_zero_even_when_tests_pass():
    assert grs_reward(1.0, 1.0, 1.0, is_hack=True) == 0.0


def test_grs_differentiates_passing_trajectories_monotonically():
    """Among passers, strictly better craftsmanship/conciseness => strictly higher reward."""
    rewards = [grs_reward(1.0, s, s) for s in (0.5, 0.7, 0.9, 1.0)]
    assert rewards == sorted(rewards)
    assert len(set(rewards)) == len(rewards)


def test_grs_group_matches_mimo_envs_product_formula():
    """GRS must equal `mimo_envs.verify_rollout()["r_grs"]`, i.e. the plain triple product.

    That is what the read-only evaluator reports as `val_grs_score`, so training on this
    quantity optimizes the reported metric directly.
    """
    recs = [
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False},
        {"r_test": 1.0, "s_sol": 0.6, "s_beh": 0.8, "is_hack": False},
        {"r_test": 0.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False},
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": True},
    ]
    got = grs_synthesize_group(recs, contrastive=False)
    want = [1.0, 0.48, 0.0, 0.0]
    assert got == pytest.approx(want, abs=TOL)


def test_grs_contrastive_keeps_failures_zero_and_is_flat_without_spread():
    """Opt-in contrastive calibration must not resurrect failures, nor invent rubric spread."""
    flat = [{"r_test": 1.0, "s_sol": 0.8, "s_beh": 0.8, "is_hack": False} for _ in range(3)]
    flat.append({"r_test": 0.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False})
    out = grs_synthesize_group(flat, contrastive=True)
    assert out[3] == 0.0
    assert out[0] == out[1] == out[2] == pytest.approx(1.0, abs=TOL)

    spread = [
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False},
        {"r_test": 1.0, "s_sol": 0.5, "s_beh": 0.6, "is_hack": False},
    ]
    out = grs_synthesize_group(spread, contrastive=True, contrastive_floor=0.5)
    assert out[0] == pytest.approx(1.0, abs=TOL)
    assert out[1] == pytest.approx(0.5, abs=TOL)


# ============================================================================================
# Ranking / quality factors
# ============================================================================================


def test_normalized_ranks_ties_average_and_all_equal_is_flat_half():
    assert normalized_ranks([5.0, 5.0, 5.0]) == pytest.approx([0.5, 0.5, 0.5], abs=TOL)
    assert normalized_ranks([1.0, 2.0, 3.0]) == pytest.approx([0.0, 0.5, 1.0], abs=TOL)
    # Ties span positions 0 and 1 -> both get mean position 0.5 / (n-1) = 0.25
    assert normalized_ranks([1.0, 1.0, 9.0]) == pytest.approx([0.25, 0.25, 1.0], abs=TOL)


def test_quality_factors_bounds_and_no_change_when_indistinguishable():
    f = quality_factors([1.0, 2.0, 3.0], beta=0.5)
    assert f == pytest.approx([0.5, 1.0, 1.5], abs=TOL)
    assert all(x > 0 for x in f)
    # Rubric cannot distinguish -> GAR must become a no-op (every factor exactly 1).
    assert quality_factors([7.0] * 4, beta=0.9) == pytest.approx([1.0] * 4, abs=TOL)


def test_quality_factors_rejects_beta_that_could_flip_advantage_sign():
    with pytest.raises(ValueError):
        quality_factors([1.0, 2.0], beta=1.0)
    with pytest.raises(ValueError):
        quality_factors([1.0, 2.0], beta=-0.1)


# ============================================================================================
# GAR -- sum preservation
# ============================================================================================


def _sum_over_passing(adv, passed, is_hack):
    return sum(a for a, p, h in zip(adv, passed, is_hack) if p and not h)


def test_gar_preserves_sum_and_reorders_credit():
    adv = [1.0, 2.0, 3.0, 4.0]
    passed = [True] * 4
    is_hack = [False] * 4
    quality = [0.4, 0.6, 0.8, 1.0]
    out, st = gar_redistribute(adv, passed, is_hack, quality, beta=0.5)

    assert st.applied
    assert sum(out) == pytest.approx(sum(adv), abs=TOL)
    # Credit moved toward the higher-quality trajectories.
    assert out[3] / adv[3] > out[0] / adv[0]


def test_gar_sum_preserved_exactly_in_the_canonical_lambda_formula():
    """Direct check of lambda = sum A_j / sum (f_j A_j) and A'_i = lambda f_i A_i."""
    adv = [0.5, 1.5, -0.25]
    quality = [0.9, 0.3, 0.6]
    out, st = gar_redistribute(adv, [True] * 3, [False] * 3, quality, beta=0.5)

    f = quality_factors(quality, beta=0.5)
    lam = sum(adv) / sum(fi * a for fi, a in zip(f, adv))
    assert st.lam == pytest.approx(lam, abs=TOL)
    assert out == pytest.approx([lam * fi * a for fi, a in zip(f, adv)], abs=TOL)
    assert sum(out) == pytest.approx(sum(adv), abs=TOL)


def test_gar_sum_preserved_over_randomized_groups():
    """Fuzz many shapes; the invariant must hold in every branch that gets exercised."""
    rng = random.Random(1234)
    branches = set()
    for _ in range(3000):
        n = rng.randint(1, 8)
        adv = [rng.uniform(-3, 3) for _ in range(n)]
        passed = [rng.random() < 0.6 for _ in range(n)]
        is_hack = [rng.random() < 0.2 for _ in range(n)]
        quality = [rng.choice([0.25, 0.5, 0.5, 0.75, 1.0]) for _ in range(n)]

        out, st = gar_redistribute(adv, passed, is_hack, quality, beta=0.5)
        branches.add(st.skip_reason if not st.applied else "applied")

        before = _sum_over_passing(adv, passed, is_hack)
        after = _sum_over_passing(out, passed, is_hack)
        assert after == pytest.approx(before, abs=1e-7), f"sum broke: {adv} {passed} {is_hack}"

    # The fuzz must actually reach the interesting paths, else the test proves little.
    assert "applied" in branches
    assert "degenerate_passing_set" in branches


def test_gar_skips_when_denominator_vanishes_and_still_preserves_sum():
    """den = 0.5*3 + 1.5*(-1) = 0 while num = 2 != 0.

    The fallback must leave P untouched. Setting lambda=1 but still applying f would emit
    sum = 0 != 2 and silently break sum preservation -- this test pins that down.
    """
    adv = [3.0, -1.0]
    quality = [0.1, 0.9]  # -> f = [0.5, 1.5]
    out, st = gar_redistribute(adv, [True, True], [False, False], quality, beta=0.5)

    assert not st.applied
    assert st.skip_reason == "ill_conditioned_denominator"
    assert out == pytest.approx(adv, abs=TOL)
    assert sum(out) == pytest.approx(sum(adv), abs=TOL)


def test_gar_skips_instead_of_clamping_when_lambda_explodes():
    """A near-cancelling denominator gives a huge lambda; skipping keeps BOTH the sum
    invariant and numerical stability (clamping lambda would preserve neither)."""
    adv = [3.0, -1.0 + 1e-6]
    quality = [0.1, 0.9]
    out, st = gar_redistribute(adv, [True, True], [False, False], quality, beta=0.5, lam_max=10.0)

    assert not st.applied
    assert st.skip_reason == "lambda_clamped"
    assert abs(st.lam) > 10.0
    assert sum(out) == pytest.approx(sum(adv), abs=TOL)


def test_gar_single_passing_trajectory_is_untouched():
    adv = [2.0, -1.0, -1.0]
    out, st = gar_redistribute(adv, [True, False, False], [False] * 3, [1.0, 0.5, 0.5])
    assert not st.applied
    assert st.skip_reason == "degenerate_passing_set"
    assert out == pytest.approx(adv, abs=TOL)


def test_gar_leaves_failing_trajectories_untouched():
    """The pass/fail gradient GRPO already provides must survive GAR."""
    adv = [1.0, 2.0, -5.0, -4.0]
    passed = [True, True, False, False]
    out, _ = gar_redistribute(adv, passed, [False] * 4, [0.4, 0.9, 1.0, 1.0], beta=0.5)
    assert out[2] == pytest.approx(-5.0, abs=TOL)
    assert out[3] == pytest.approx(-4.0, abs=TOL)


# ============================================================================================
# GAR -- hack-zeroing / zero leakage
# ============================================================================================


def test_hack_zeroing_sets_exact_zero():
    adv = [9.9, 1.0, 2.0]
    out, st = gar_redistribute(adv, [True, True, True], [True, False, False], [1.0, 0.4, 0.9])
    assert out[0] == 0.0, "a hacking trajectory must contribute exactly zero gradient"
    assert st.n_hack == 1


def test_hack_zeroing_does_not_leak_into_other_trajectories():
    """Zero leakage, proved by perturbation insensitivity.

    The hacked trajectory's advantage is varied over a huge range; every non-hacked
    trajectory's output must be bit-for-bit identical, i.e. no part of the hacked
    trajectory's advantage mass is ever redistributed to anyone else.
    """
    passed = [True, True, True]
    is_hack = [True, False, False]
    quality = [1.0, 0.4, 0.9]

    base = None
    for hacked_adv in (-1e6, -3.0, 0.0, 1.0, 7.5, 1e6):
        out, _ = gar_redistribute([hacked_adv, 1.0, 2.0], passed, is_hack, quality, beta=0.5)
        assert out[0] == 0.0
        if base is None:
            base = out[1:]
        else:
            assert out[1:] == base, "hacked advantage leaked into a non-hacked trajectory"


def test_hack_is_excluded_from_the_preserved_sum():
    """sum over P must be computed on the non-hacked passers only."""
    adv = [100.0, 1.0, 3.0]
    passed = [True, True, True]
    is_hack = [True, False, False]
    out, st = gar_redistribute(adv, passed, is_hack, [1.0, 0.2, 0.8], beta=0.5)

    assert st.n_passing == 2
    assert st.sum_before == pytest.approx(4.0, abs=TOL)  # 1.0 + 3.0, the 100.0 excluded
    assert out[1] + out[2] == pytest.approx(4.0, abs=TOL)
    assert sum(out) == pytest.approx(4.0, abs=TOL)


def test_all_hacked_group_yields_all_zero_advantages():
    out, st = gar_redistribute([5.0, -2.0], [True, True], [True, True], [1.0, 1.0])
    assert out == [0.0, 0.0]
    assert st.n_passing == 0


# ============================================================================================
# Batched / multi-group application
# ============================================================================================


def test_gar_batch_applies_per_group_independently():
    adv = [1.0, 2.0, 10.0, 20.0]
    gids = ["p0", "p0", "p1", "p1"]
    passed = [True, True, True, True]
    is_hack = [False, False, False, False]
    quality = [0.3, 0.9, 0.3, 0.9]

    out, stats = gar_redistribute_batch(adv, gids, passed, is_hack, quality, beta=0.5)
    assert len(stats) == 2
    assert out[0] + out[1] == pytest.approx(3.0, abs=TOL)
    assert out[2] + out[3] == pytest.approx(30.0, abs=TOL)


def test_gar_batch_is_invariant_to_row_interleaving():
    """Group membership comes from the uid, not row order."""
    adv = [1.0, 10.0, 2.0, 20.0]
    gids = ["a", "b", "a", "b"]
    quality = [0.3, 0.3, 0.9, 0.9]
    out, _ = gar_redistribute_batch(adv, gids, [True] * 4, [False] * 4, quality, beta=0.5)
    assert out[0] + out[2] == pytest.approx(3.0, abs=TOL)
    assert out[1] + out[3] == pytest.approx(30.0, abs=TOL)


def test_gar_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError):
        gar_redistribute([1.0, 2.0], [True], [False, False], [1.0, 1.0])
