"""MiMo-V2.6 **GRS** (Groupwise Reward Synthesis) and **GAR** (Groupwise Advantage
Redistribution), implemented as a dependency-free core.

Provenance
----------
Implemented against the text of arXiv:2610.11959, "MiMo-V2.6: Scaling Reinforcement Learning
Towards Self-Improvement" (Xiaomi LLM-Core Team, Oct 2026), sections 4.3.1 (GRS, offline
rubrics) and 4.3.2 (GAR, online grading). The two equations this module implements are quoted
verbatim below. The paper's own motivation for both: "binary test rewards provide a scalable
correctness signal but do not distinguish implementation quality or problem-solving behavior
among passing solutions."

**GRS**, paper Eq. (2):

    R_i = R_i^test * S_i^sol * S_i^beh

where ``R^test`` is "the original binary test reward", ``S^sol`` is "a solution score ... for
the quality of the implementation" and ``S^beh`` is "a behavior score ... for how the agent
approached and verified its work". "Failed trajectories retain zero reward", and "even when
every rollout in a group passes the tests, differences in the product of the two rubric scores
can still provide a learning signal".

**GAR**, paper Eq. (3):

    lambda = sum_{j in P} A_j / sum_{j in P} f_j A_j
    A'_i   = lambda * f_i * A_i   for i in P
    A'_i   = A_i                  for i not in P

where ``R_i`` is "the effective binary reward after hack correction", ``R_bar`` is the group
mean, ``A_i = R_i - R_bar``, ``P = {i : R_i = 1}`` is the passing set, and ``f_i in (0, 1]`` are
"quality factors" that "first downweight lower-quality passes". The paper states the invariant
directly: "This uncapped update preserves sum_{i in P} A'_i = sum_{i in P} A_i ... without
altering failed trajectories."

Three details that are easy to get wrong, all taken from the paper rather than inferred:

* **Hack correction happens on the reward, before group statistics.** Per section 4.2.6, the
  groupwise grader "sets the effective reward of confirmed hacking trajectories to zero before
  recomputing group statistics and advantages". A hacking trajectory therefore ends up looking
  exactly like a failure (negative advantage), *not* with a zeroed advantage, and it is excluded
  from ``P`` so its rubric scores never enter the ranking or ``lambda``.
* **Advantages are mean-subtracted only** (``A_i = R_i - R_bar``), with no standard-deviation
  normalization.
* **A final zero-mean recentering** is applied across all trajectories, failed ones included,
  after the rescale.

The paper caps ``lambda`` in practice ("we cap the common rescaling factor to prevent excessive
amplification of positive advantages"; the value is not given). Capping necessarily breaks the
sum identity, so :func:`gar_advantages` reports ``lam_capped`` and ``sum_preserved`` per group
instead of hiding it -- the invariant is exact for the uncapped update, which is what the
paper's claim covers. Unusable grader output "fall[s] back to the original advantages", which is
what every degenerate branch here does.

The core is pure Python (no numpy / torch) so the invariants are unit-testable anywhere; see
``test_grs_gar.py``. ``mimo_gar_hook.py`` is the only torch/verl-aware adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------
# GRS -- Groupwise Reward Synthesis (paper section 4.3.1, Eq. 2)
# --------------------------------------------------------------------------------------------


def grs_reward(r_test: float, s_sol: float, s_beh: float, is_hack: bool = False) -> float:
    """Paper Eq. (2): ``R_i = R_i^test * S_i^sol * S_i^beh``.

    A confirmed hack forces a hard zero, and because ``R_test`` is 0 for any failing trajectory
    the product is 0 there too -- the multiplicative form is what "keeps rubric supervision tied
    to test outcomes", so craftsmanship can never rescue a wrong answer.
    """
    if is_hack:
        return 0.0
    return float(r_test) * float(s_sol) * float(s_beh)


def grs_synthesize_group(
    records: list[dict],
    contrastive: bool = False,
    contrastive_floor: float = 0.5,
) -> list[float]:
    """Synthesize GRS rewards for one group of rollouts sharing a prompt.

    ``records`` entries need ``r_test``, ``s_sol``, ``s_beh`` and optionally ``is_hack`` --
    exactly the dict ``mimo_envs.verify_rollout`` returns.

    ``contrastive=False`` (default, and what the training runs use) is the plain Eq. (2)
    product, which equals ``mimo_envs``' ``r_grs`` and hence the ``val_grs_score`` reported by
    the read-only evaluator.

    ``contrastive=True`` additionally min-max calibrates the *quality* term across the group's
    passing set onto ``[contrastive_floor, 1]``. This is a local extension, not from the paper:
    it makes the rubric signal relative to sibling rollouts so that a group whose passers are
    all equally clean yields a flat reward instead of rubric noise. Opt-in, because it moves the
    reward off the reported metric.
    """
    base = [
        grs_reward(r["r_test"], r["s_sol"], r["s_beh"], bool(r.get("is_hack", False)))
        for r in records
    ]
    if not contrastive:
        return base

    passing = [i for i, b in enumerate(base) if b > 0.0]
    if len(passing) <= 1:
        return base

    quals = [float(records[i]["s_sol"]) * float(records[i]["s_beh"]) for i in passing]
    q_lo, q_hi = min(quals), max(quals)
    out = list(base)
    if q_hi - q_lo <= 1e-12:
        for i in passing:
            out[i] = float(records[i]["r_test"])
        return out
    for i, q in zip(passing, quals):
        cal = contrastive_floor + (1.0 - contrastive_floor) * (q - q_lo) / (q_hi - q_lo)
        out[i] = float(records[i]["r_test"]) * cal
    return out


# --------------------------------------------------------------------------------------------
# Quality factors f_i in (0, 1]
# --------------------------------------------------------------------------------------------


def normalized_ranks(values: list[float]) -> list[float]:
    """Map ``values`` to ``u in [0, 1]`` by ascending rank, averaging ties.

    The paper's grader "ranks the passing solutions, with ties allowed". Tied entries get the
    same ``u`` (the mean of the positions they span), so the result is permutation-invariant and
    an all-equal group lands on a uniform ``u = 0.5``.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]  # a lone pass is the best pass -> f = 1, no downweighting
    order = sorted(range(n), key=lambda i: values[i])
    u = [0.0] * n
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and values[order[end + 1]] == values[order[pos]]:
            end += 1
        mean_pos = (pos + end) / 2.0
        for k in range(pos, end + 1):
            u[order[k]] = mean_pos / (n - 1)
        pos = end + 1
    return u


def quality_factors(qualities: list[float], f_min: float = 0.5) -> list[float]:
    """Rank-based quality factors ``f in [f_min, 1]``, per the paper's ``f_i in (0, 1]``.

    ``f_i = f_min + (1 - f_min) * u_i``: the best-ranked pass keeps ``f = 1`` and lower-quality
    passes are *downweighted* (the paper's "first downweight lower-quality passes"). Requiring
    ``f_min > 0`` keeps every factor strictly positive, so no trajectory's advantage can have
    its sign flipped -- a negative factor would turn a reward into a penalty.

    Note a useful consequence of Eq. (3): any *uniform* set of factors is an exact no-op, since
    ``lambda = 1/c`` when every ``f_i = c``. So a group the grader cannot differentiate is left
    untouched no matter what ``f_min`` is.
    """
    if not 0.0 < f_min <= 1.0:
        raise ValueError(f"f_min must satisfy 0 < f_min <= 1, got {f_min}")
    return [f_min + (1.0 - f_min) * u for u in normalized_ranks(qualities)]


# --------------------------------------------------------------------------------------------
# GAR -- Groupwise Advantage Redistribution (paper section 4.3.2, Eq. 3)
# --------------------------------------------------------------------------------------------


@dataclass
class GarStats:
    """Diagnostics for one GAR group application."""

    n: int = 0
    n_passing: int = 0
    n_hack: int = 0
    lam: float = 1.0
    lam_capped: bool = False
    applied: bool = False
    skip_reason: str = ""
    sum_before: float = 0.0
    sum_after: float = 0.0
    sum_preserved: bool = True
    factors: list[float] = field(default_factory=list)


def gar_advantages(
    r_test: list[float],
    is_hack: list[bool],
    quality: list[float],
    rewards: list[float] | None = None,
    f_min: float = 0.5,
    lam_cap: float | None = None,
    eps: float = 1e-8,
    recenter: bool = True,
) -> tuple[list[float], GarStats]:
    """Compute one group's GAR advantages, following paper section 4.3.2 end to end.

    Args:
        r_test: binary test outcome per trajectory, in ``{0, 1}``.
        is_hack: confirmed reward-hacking mask. Hack correction zeroes these rewards *before*
            group statistics are taken, so a hack is treated exactly like a failure.
        quality: the grader's quality key per trajectory (higher is better); only the
            within-``P`` ranking matters. In this experiment it is ``S^sol * S^beh``.
        rewards: optional per-trajectory reward to use in place of the binary ``r_test`` when
            forming ``A_i = R_i - R_bar``. ``None`` (default) is the paper-exact binary base.
            Passing the GRS reward here is the GRS+GAR composition this experiment runs; note
            that then quality enters twice (through the reward *and* through ``f``), which the
            paper avoids by applying GRS and GAR to "distinct subsets" of tasks.
        f_min: lowest quality factor; ``f in [f_min, 1]``.
        lam_cap: cap on ``|lambda|``. ``None`` is the paper's "uncapped update", the one whose
            sum identity is exact. A finite cap matches "in practice, we cap the common
            rescaling factor", and is reported via ``lam_capped``/``sum_preserved``.
        eps: below this ``|denominator|``, treat the grader output as unusable and "fall back to
            the original advantages".
        recenter: subtract the group mean from all advantages afterwards, "including the failed
            ones, to get zero-mean advantages".

    Returns:
        ``(advantages, stats)``.
    """
    n = len(r_test)
    if not (len(is_hack) == len(quality) == n):
        raise ValueError("r_test/is_hack/quality must have equal length")
    if rewards is not None and len(rewards) != n:
        raise ValueError("rewards must have the same length as r_test")
    st = GarStats(n=n, n_hack=sum(1 for h in is_hack if h))
    if n == 0:
        return [], st

    # (1) Hack correction on the *reward*, before any group statistic is computed.
    base = [float(x) for x in (rewards if rewards is not None else r_test)]
    r_eff = [0.0 if h else b for b, h in zip(base, is_hack)]
    # The passing set is defined by the hack-corrected binary outcome, so a hacking trajectory
    # is never a member however good its rubric scores look.
    passing_flag = [(not h) and t >= 1.0 - 1e-12 for t, h in zip(r_test, is_hack)]

    # (2) Group statistics and mean-subtracted advantages (no std normalization).
    r_bar = sum(r_eff) / n
    adv = [r - r_bar for r in r_eff]

    # (3) Passing set P
    P = [i for i in range(n) if passing_flag[i]]
    st.n_passing = len(P)
    st.sum_before = sum(adv[i] for i in P)
    st.sum_after = st.sum_before

    out = list(adv)
    if len(P) == 0:
        st.skip_reason = "empty_passing_set"
        return _finish(out, st, recenter)

    # (4) Quality factors over P
    f = quality_factors([quality[i] for i in P], f_min=f_min)
    st.factors = list(f)

    # (5) Eq. (3): sum-preserving rescale
    num = sum(adv[i] for i in P)
    den = sum(fi * adv[i] for fi, i in zip(f, P))
    if abs(den) < eps:
        # Unusable: fall back to the original advantages.
        st.skip_reason = "ill_conditioned_denominator"
        return _finish(out, st, recenter)

    lam = num / den
    if lam_cap is not None and abs(lam) > lam_cap:
        lam = lam_cap if lam > 0 else -lam_cap
        st.lam_capped = True
        st.sum_preserved = False  # capping trades the sum identity for stability, by design

    for fi, i in zip(f, P):
        out[i] = lam * fi * adv[i]

    st.lam = lam
    st.applied = True
    st.sum_after = sum(out[i] for i in P)
    return _finish(out, st, recenter)


def _finish(adv: list[float], st: GarStats, recenter: bool) -> tuple[list[float], GarStats]:
    """Apply the paper's final zero-mean recentering across all trajectories."""
    if recenter and adv:
        mean = sum(adv) / len(adv)
        adv = [a - mean for a in adv]
    return adv, st


def gar_advantages_batch(
    group_ids: list,
    r_test: list[float],
    is_hack: list[bool],
    quality: list[float],
    rewards: list[float] | None = None,
    **kw,
) -> tuple[list[float], list[GarStats]]:
    """Apply :func:`gar_advantages` independently per rollout group over a flat batch.

    Groups are keyed by ``group_ids`` (verl's per-prompt uid), matching how GRPO groups rows, so
    row order within the batch is irrelevant.
    """
    n = len(group_ids)
    if not (len(r_test) == len(is_hack) == len(quality) == n):
        raise ValueError(
            f"group_ids/r_test/is_hack/quality must have equal length; got "
            f"{n}/{len(r_test)}/{len(is_hack)}/{len(quality)}"
        )
    if rewards is not None and len(rewards) != n:
        raise ValueError(f"rewards must have length {n}, got {len(rewards)}")

    buckets: dict = {}
    for i, g in enumerate(group_ids):
        buckets.setdefault(g, []).append(i)

    out = [0.0] * n
    stats = []
    for idx in buckets.values():
        new, st = gar_advantages(
            [r_test[i] for i in idx],
            [is_hack[i] for i in idx],
            [quality[i] for i in idx],
            rewards=None if rewards is None else [rewards[i] for i in idx],
            **kw,
        )
        for slot, i in enumerate(idx):
            out[i] = new[slot]
        stats.append(st)
    return out, stats
