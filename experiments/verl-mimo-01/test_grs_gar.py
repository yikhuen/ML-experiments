"""Deterministic unit tests for MiMo-V2.6 GRS / GAR (`mimo_grs_gar.py`).

Pinned against the text of arXiv:2610.11959 sections 4.3.1-4.3.2 and 4.2.6. The two headline
invariants:

* **Sum preservation of the Eq. (3) rescale** -- the paper's own claim, "This uncapped update
  preserves sum_{i in P} A'_i = sum_{i in P} A_i ... without altering failed trajectories".
  GAR must only redistribute credit inside the passing set, never change how much total credit
  the group contributes. Tested in the closed lambda form, under a seeded fuzz that asserts it
  reaches the interesting branches, and in every degenerate branch.
* **Zero leakage of hack-zeroing** -- a confirmed hack's reward is zeroed before group
  statistics are taken (section 4.2.6), it is excluded from ``P``, and its rubric scores have
  provably zero influence on any other trajectory's advantage.

Run: ``python -m pytest experiments/verl-mimo-01/test_grs_gar.py -q`` (pure Python, no GPU).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimo_grs_gar import (  # noqa: E402
    gar_advantages,
    gar_advantages_batch,
    grs_reward,
    grs_synthesize_group,
    normalized_ranks,
    quality_factors,
)

TOL = 1e-9


# ============================================================================================
# GRS -- paper Eq. (2): R_i = R_i^test * S_i^sol * S_i^beh
# ============================================================================================


def test_grs_is_exactly_the_eq2_product():
    assert grs_reward(1.0, 0.8, 0.5) == pytest.approx(0.4, abs=TOL)
    assert grs_reward(1.0, 1.0, 1.0) == pytest.approx(1.0, abs=TOL)


def test_grs_failed_trajectories_retain_zero_reward():
    """Paper: "Failed trajectories retain zero reward." Craftsmanship cannot rescue a failure."""
    for s_sol in (0.45, 0.8, 1.0):
        for s_beh in (0.55, 0.9, 1.0):
            assert grs_reward(0.0, s_sol, s_beh) == 0.0


def test_grs_hack_is_hard_zero_even_when_tests_pass():
    assert grs_reward(1.0, 1.0, 1.0, is_hack=True) == 0.0


def test_grs_gives_signal_when_every_rollout_passes():
    """Paper: "even when every rollout in a group passes the tests, differences in the product
    of the two rubric scores can still provide a learning signal".

    This is exactly the case where GAR alone is vacuous (see the companion GAR test), which is
    why the two methods are complementary.
    """
    recs = [
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0},
        {"r_test": 1.0, "s_sol": 0.6, "s_beh": 0.8},
        {"r_test": 1.0, "s_sol": 0.5, "s_beh": 0.55},
    ]
    out = grs_synthesize_group(recs)
    assert len(set(out)) == 3, "all-pass group must still be differentiated by GRS"
    assert out == sorted(out, reverse=True)


def test_grs_matches_mimo_envs_product_formula():
    """GRS must equal `mimo_envs.verify_rollout()["r_grs"]`, the metric eval_mimo.py reports."""
    recs = [
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False},
        {"r_test": 1.0, "s_sol": 0.6, "s_beh": 0.8, "is_hack": False},
        {"r_test": 0.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": False},
        {"r_test": 1.0, "s_sol": 1.0, "s_beh": 1.0, "is_hack": True},
    ]
    assert grs_synthesize_group(recs) == pytest.approx([1.0, 0.48, 0.0, 0.0], abs=TOL)


def test_grs_contrastive_keeps_failures_zero_and_invents_no_spread():
    flat = [{"r_test": 1.0, "s_sol": 0.8, "s_beh": 0.8} for _ in range(3)]
    flat.append({"r_test": 0.0, "s_sol": 1.0, "s_beh": 1.0})
    out = grs_synthesize_group(flat, contrastive=True)
    assert out[3] == 0.0
    assert out[0] == out[1] == out[2] == pytest.approx(1.0, abs=TOL)


# ============================================================================================
# Quality factors -- paper: f_i in (0, 1], "first downweight lower-quality passes"
# ============================================================================================


def test_quality_factors_lie_in_zero_one_and_best_keeps_full_weight():
    f = quality_factors([0.3, 0.6, 0.9], f_min=0.5)
    assert f == pytest.approx([0.5, 0.75, 1.0], abs=TOL)
    assert all(0.0 < x <= 1.0 for x in f), "paper requires f_i in (0, 1]"
    assert max(f) == pytest.approx(1.0, abs=TOL), "best pass is not downweighted"


def test_quality_factors_handle_ties_and_single_pass():
    assert quality_factors([7.0] * 4, f_min=0.4) == pytest.approx([0.7] * 4, abs=TOL)
    assert quality_factors([0.8], f_min=0.5) == pytest.approx([1.0], abs=TOL)


def test_quality_factors_reject_nonpositive_f_min_that_would_flip_signs():
    with pytest.raises(ValueError):
        quality_factors([1.0, 2.0], f_min=0.0)
    with pytest.raises(ValueError):
        quality_factors([1.0, 2.0], f_min=1.5)


def test_normalized_ranks_average_ties():
    assert normalized_ranks([1.0, 2.0, 3.0]) == pytest.approx([0.0, 0.5, 1.0], abs=TOL)
    assert normalized_ranks([1.0, 1.0, 9.0]) == pytest.approx([0.25, 0.25, 1.0], abs=TOL)


# ============================================================================================
# GAR -- Eq. (3) sum preservation
# ============================================================================================


def _sum_over_P(adv, r_test, is_hack):
    return sum(a for a, t, h in zip(adv, r_test, is_hack) if t >= 1.0 and not h)


def test_gar_matches_the_closed_eq3_formula_exactly():
    """Recompute lambda = sum A_j / sum f_j A_j by hand and compare, with recentering off."""
    r_test = [1.0, 1.0, 1.0, 0.0]
    is_hack = [False] * 4
    quality = [0.9, 0.5, 0.7, 0.0]

    out, st = gar_advantages(r_test, is_hack, quality, f_min=0.5, recenter=False)

    r_bar = 0.75
    adv = [1 - r_bar, 1 - r_bar, 1 - r_bar, 0 - r_bar]
    P = [0, 1, 2]
    f = quality_factors([quality[i] for i in P], f_min=0.5)
    lam = sum(adv[i] for i in P) / sum(fi * adv[i] for fi, i in zip(f, P))

    assert st.applied and not st.lam_capped
    assert st.lam == pytest.approx(lam, abs=TOL)
    assert out[:3] == pytest.approx([lam * fi * adv[i] for fi, i in zip(f, P)], abs=TOL)
    assert out[3] == pytest.approx(adv[3], abs=TOL), "failed trajectory must be unaltered"
    assert sum(out[:3]) == pytest.approx(sum(adv[i] for i in P), abs=TOL)


def test_gar_redistributes_credit_toward_higher_quality_passes():
    r_test = [1.0, 1.0, 0.0]
    out, st = gar_advantages(r_test, [False] * 3, [0.2, 1.0, 0.0], f_min=0.5, recenter=False)
    assert st.applied
    assert out[1] > out[0], "higher-quality pass must receive more credit"
    assert sum(out[:2]) == pytest.approx(st.sum_before, abs=TOL)


def test_gar_sum_preserved_over_randomized_groups():
    """Fuzz; the uncapped identity must hold in every branch the fuzz reaches."""
    rng = random.Random(20261129)
    branches = set()
    for _ in range(4000):
        n = rng.randint(1, 8)
        r_test = [float(rng.random() < 0.55) for _ in range(n)]
        is_hack = [rng.random() < 0.2 for _ in range(n)]
        quality = [rng.choice([0.25, 0.5, 0.5, 0.75, 1.0]) for _ in range(n)]

        out, st = gar_advantages(
            r_test, is_hack, quality, f_min=0.5, lam_cap=None, recenter=False
        )
        branches.add("applied" if st.applied else st.skip_reason)

        if st.applied:
            assert st.sum_after == pytest.approx(st.sum_before, abs=1e-7)
        after = _sum_over_P(out, r_test, is_hack)
        assert after == pytest.approx(st.sum_before, abs=1e-7), f"{r_test} {is_hack} {quality}"

    assert "applied" in branches
    assert "empty_passing_set" in branches
    # All-pass groups give R_bar = 1, hence A = 0 everywhere and a vanishing denominator.
    assert "ill_conditioned_denominator" in branches


def test_gar_is_vacuous_when_every_rollout_passes():
    """With a binary base, an all-pass group has R_bar = 1 so every advantage is 0.

    This is the structural reason GRS exists: GAR alone cannot differentiate an all-pass group.
    """
    out, st = gar_advantages([1.0] * 4, [False] * 4, [0.2, 0.5, 0.8, 1.0], recenter=False)
    assert not st.applied
    assert st.skip_reason == "ill_conditioned_denominator"
    assert out == pytest.approx([0.0] * 4, abs=TOL)


def test_gar_uniform_quality_is_an_exact_no_op():
    """Any uniform factor set cancels: lambda = 1/c, so lambda*f_i = 1. Independent of f_min."""
    r_test = [1.0, 1.0, 1.0, 0.0, 0.0]
    for f_min in (0.1, 0.5, 1.0):
        out, st = gar_advantages(
            r_test, [False] * 5, [0.6] * 5, f_min=f_min, recenter=False
        )
        assert st.applied
        assert out == pytest.approx([0.4, 0.4, 0.4, -0.6, -0.6], abs=TOL)


def test_gar_falls_back_to_original_advantages_when_unusable():
    out, st = gar_advantages([0.0, 0.0, 0.0], [False] * 3, [1.0, 1.0, 1.0], recenter=False)
    assert not st.applied
    assert st.skip_reason == "empty_passing_set"
    assert out == pytest.approx([0.0, 0.0, 0.0], abs=TOL)


def test_gar_single_pass_keeps_full_weight_and_preserves_sum():
    r_test = [1.0, 0.0, 0.0]
    out, st = gar_advantages(r_test, [False] * 3, [0.3, 0.0, 0.0], f_min=0.5, recenter=False)
    assert st.factors == pytest.approx([1.0], abs=TOL)
    assert out[0] == pytest.approx(1.0 - 1.0 / 3.0, abs=TOL)
    assert sum(out[:1]) == pytest.approx(st.sum_before, abs=TOL)


def test_gar_capping_lambda_is_reported_not_hidden():
    """The paper caps lambda in practice; capping cannot preserve the sum, so say so."""
    out, st = gar_advantages(
        [1.0, 1.0, 0.0], [False] * 3, [0.1, 1.0, 0.0], f_min=0.5, lam_cap=1.0, recenter=False
    )
    assert st.applied and st.lam_capped
    assert st.sum_preserved is False
    assert st.sum_after != pytest.approx(st.sum_before, abs=1e-6)


def test_gar_uncapped_reports_sum_preserved_true():
    out, st = gar_advantages(
        [1.0, 1.0, 0.0], [False] * 3, [0.1, 1.0, 0.0], f_min=0.5, lam_cap=None, recenter=False
    )
    assert st.applied and not st.lam_capped and st.sum_preserved


# ============================================================================================
# GAR -- hack correction (paper section 4.2.6) and zero leakage
# ============================================================================================


def test_hack_correction_zeroes_the_reward_before_group_statistics():
    """Paper: the grader "sets the effective reward of confirmed hacking trajectories to zero
    before recomputing group statistics and advantages".

    So a hack is treated exactly like a failure -- group mean 1/3, hack advantage -1/3 -- and is
    excluded from P however good its rubric scores are.
    """
    r_test = [1.0, 1.0, 0.0]
    is_hack = [True, False, False]
    out, st = gar_advantages(r_test, is_hack, [1.0, 0.4, 0.0], f_min=0.5, recenter=False)

    assert st.n_hack == 1
    assert st.n_passing == 1, "the hacking trajectory must not be in P"
    assert out[0] == pytest.approx(-1.0 / 3.0, abs=TOL), "hack behaves as a failure"
    assert out[2] == pytest.approx(-1.0 / 3.0, abs=TOL)


def test_hack_rubric_scores_never_leak_into_other_trajectories():
    """Zero leakage, proved by perturbation insensitivity.

    A confirmed hack's quality score is swept over a huge range; because the hack is excluded
    from P before the ranking and lambda are computed, every other trajectory's advantage must
    come out bit-for-bit identical.
    """
    r_test = [1.0, 1.0, 1.0, 0.0]
    is_hack = [True, False, False, False]

    base = None
    for hacked_quality in (-1e6, 0.0, 0.5, 1.0, 1e6):
        out, st = gar_advantages(
            r_test, is_hack, [hacked_quality, 0.4, 0.9, 0.0], f_min=0.5, recenter=False
        )
        assert st.n_passing == 2
        if base is None:
            base = out[1:]
        else:
            assert out[1:] == base, "hacked trajectory's rubric score leaked"


def test_hack_cannot_receive_redistributed_credit():
    """A hacking trajectory must never be handed positive advantage by the rescale."""
    out, st = gar_advantages(
        [1.0, 1.0, 1.0], [True, False, False], [1.0, 0.3, 0.9], f_min=0.5, recenter=False
    )
    assert out[0] < 0.0
    assert st.n_passing == 2


def test_all_hacked_group_collapses_to_zero_advantages():
    out, st = gar_advantages([1.0, 1.0], [True, True], [1.0, 1.0], recenter=False)
    assert st.n_passing == 0
    assert out == pytest.approx([0.0, 0.0], abs=TOL)


# ============================================================================================
# Final recentering (paper section 4.3.2)
# ============================================================================================


def test_recentering_yields_zero_mean_over_all_trajectories():
    """Paper subtracts the group mean from all advantages, "including the failed ones"."""
    out, _ = gar_advantages(
        [1.0, 1.0, 0.0, 0.0], [False] * 4, [0.2, 0.9, 0.0, 0.0], f_min=0.5, recenter=True
    )
    assert sum(out) == pytest.approx(0.0, abs=TOL)


def test_recentering_preserves_relative_ordering():
    kw = dict(r_test=[1.0, 1.0, 0.0], is_hack=[False] * 3, quality=[0.2, 0.9, 0.0], f_min=0.5)
    raw, _ = gar_advantages(**kw, recenter=False)
    cen, _ = gar_advantages(**kw, recenter=True)
    shift = raw[0] - cen[0]
    assert all(r - c == pytest.approx(shift, abs=TOL) for r, c in zip(raw, cen))


# ============================================================================================
# GRS+GAR composition and batching
# ============================================================================================


def test_gar_on_a_grs_reward_base_differentiates_an_all_pass_group():
    """The composition this experiment runs: GRS rewards make an all-pass group non-degenerate,
    and GAR then redistributes within it (with the sum identity intact)."""
    r_test = [1.0, 1.0, 1.0]
    grs = [1.0, 0.6, 0.4]
    out, st = gar_advantages(
        r_test, [False] * 3, [1.0, 0.6, 0.4], rewards=grs, f_min=0.5, recenter=False
    )
    assert st.applied, "GRS rewards give the all-pass group real spread for GAR to work on"
    assert st.sum_after == pytest.approx(st.sum_before, abs=TOL)


def test_gar_batch_applies_per_group_and_ignores_row_order():
    gids = ["a", "b", "a", "b"]
    r_test = [1.0, 1.0, 0.0, 0.0]
    quality = [0.9, 0.2, 0.0, 0.0]
    out, stats = gar_advantages_batch(
        gids, r_test, [False] * 4, quality, f_min=0.5, recenter=False
    )
    assert len(stats) == 2
    # Each group is {one pass, one fail} -> R_bar = 0.5, advantages +/-0.5, single-pass no-op.
    assert out == pytest.approx([0.5, 0.5, -0.5, -0.5], abs=TOL)


def test_gar_batch_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        gar_advantages_batch(["a", "a"], [1.0, 0.0], [False], [1.0, 1.0])
