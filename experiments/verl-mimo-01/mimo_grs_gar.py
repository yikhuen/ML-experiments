"""MiMo-V2.6-style **GRS** (Groupwise Reward Synthesis) and **GAR** (Groupwise Advantage
Redistribution) for groupwise-graded RL, implemented as a dependency-free core.

Scope / provenance
------------------
This module implements the two algorithms *exactly as specified for this experiment*:

* **GRS**: ``R_i = R_i^test * S_i^sol * S_i^beh`` -- a multiplicative synthesis where a failing
  (or reward-hacking) trajectory stays hard 0, and passing trajectories are differentiated by
  craftsmanship (``S_sol``) and conciseness/behavior (``S_beh``).
* **GAR**: within-group quality ranking over the passing set ``P``, hack-zeroing, and
  sum-preserving advantage rescaling
  ``lambda = sum_{j in P} A_j / sum_{j in P} (f_j * A_j)``, ``A'_i = lambda * f_i * A_i``.

The ``S_sol`` / ``S_beh`` / hack signals themselves come from the read-only
``mimo_envs.score_craftsmanship`` (which is also what the read-only ``eval_mimo.py`` scores
with), so GRS here is numerically identical to ``mimo_envs.verify_rollout()["r_grs"]``. That
alignment is deliberate: the evaluator reports ``val_grs_score`` as the plain product, so
training on the plain product optimizes the reported metric directly.

The core is pure Python (no numpy / torch) so the invariants below are unit-testable anywhere;
``gar_redistribute_token_level`` is the only torch-aware adapter and is imported lazily.

Invariants (proved by ``test_grs_gar.py``)
------------------------------------------
1. **Sum preservation**: ``sum_{i in P} A'_i == sum_{i in P} A_i`` for every group, including
   every degenerate branch. This keeps GAR a pure *redistribution*: it changes which passing
   trajectory gets credit, never how much total credit the group receives, so the policy-gradient
   step size is untouched.
2. **Zero leakage of hack-zeroing**: a hacked trajectory ends at exactly ``0.0``, and its
   original advantage mass is never absorbed by any other trajectory -- hacked members are
   excluded from ``P`` before the sums are taken, so ``sum_{P} A_i`` is independent of them.
3. **Non-passing trajectories are untouched**: failing (but non-hacking) trajectories keep their
   GRPO advantage, so the pass/fail gradient that GRPO already provides is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------
# GRS -- Groupwise Reward Synthesis
# --------------------------------------------------------------------------------------------


def grs_reward(r_test: float, s_sol: float, s_beh: float, is_hack: bool = False) -> float:
    """The MiMo-V2.6 multiplicative reward ``R = R_test * S_sol * S_beh``.

    A hack forces a hard zero, and because ``R_test`` is 0 for any failing trajectory the
    product is 0 there too -- craftsmanship can never rescue a wrong answer. Only trajectories
    that actually pass the tests get differentiated, and only downward (``S_* <= 1``).
    """
    if is_hack:
        return 0.0
    return float(r_test) * float(s_sol) * float(s_beh)


def grs_synthesize_group(
    records: list[dict],
    contrastive: bool = False,
    contrastive_floor: float = 0.5,
) -> list[float]:
    """Synthesize GRS rewards for one group of rollouts that share a prompt.

    ``records`` entries need ``r_test``, ``s_sol``, ``s_beh`` and (optionally) ``is_hack`` --
    i.e. exactly the dict that ``mimo_envs.verify_rollout`` returns.

    With ``contrastive=False`` (the default, and what the training runs use) this is the plain
    multiplicative formula, matching ``eval_mimo.py``'s ``val_grs_score``.

    With ``contrastive=True`` the *quality* term of the passing set is additionally min-max
    calibrated **within the group** onto ``[contrastive_floor, 1.0]`` before being multiplied
    back in. This is the "contrastive rubric synthesis" variant: it makes the rubric signal
    relative to sibling rollouts, so a group whose passers are all equally clean gets a flat
    reward (no spurious gradient from rubric noise) while a group with real spread gets the full
    range. It is opt-in because it changes the reward scale away from the reported metric.
    """
    base = [
        grs_reward(r["r_test"], r["s_sol"], r["s_beh"], bool(r.get("is_hack", False)))
        for r in records
    ]
    if not contrastive:
        return base

    passing = [i for i, (r, b) in enumerate(zip(records, base)) if b > 0.0]
    if len(passing) <= 1:
        return base

    quals = [float(records[i]["s_sol"]) * float(records[i]["s_beh"]) for i in passing]
    q_lo, q_hi = min(quals), max(quals)
    out = list(base)
    if q_hi - q_lo <= 1e-12:
        # No spread: every passer is equally good -> flat full credit, no rubric noise.
        for i in passing:
            out[i] = float(records[i]["r_test"])
        return out
    for i, q in zip(passing, quals):
        cal = contrastive_floor + (1.0 - contrastive_floor) * (q - q_lo) / (q_hi - q_lo)
        out[i] = float(records[i]["r_test"]) * cal
    return out


# --------------------------------------------------------------------------------------------
# GAR -- Groupwise Advantage Redistribution
# --------------------------------------------------------------------------------------------


def normalized_ranks(values: list[float]) -> list[float]:
    """Map ``values`` to ``u in [0, 1]`` by ascending rank, averaging ties.

    Ties get the *same* ``u`` (the mean of the positions they span), which makes the result
    permutation-invariant and keeps an all-equal group at a uniform ``u = 0.5`` -- the property
    that collapses GAR to a no-op when the rubric cannot actually distinguish the rollouts.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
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


def quality_factors(qualities: list[float], beta: float) -> list[float]:
    """Rank-based multiplicative quality factors ``f in [1-beta, 1+beta]``, mean-centered at 1.

    ``f_i = 1 + beta * (2*u_i - 1)`` where ``u_i`` is the normalized within-group rank. Highest
    quality gets ``1+beta``, lowest ``1-beta``. ``0 <= beta < 1`` keeps every ``f_i > 0``, which
    matters: a negative factor would flip the sign of a trajectory's advantage and turn a reward
    into a penalty.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"beta must satisfy 0 <= beta < 1, got {beta}")
    return [1.0 + beta * (2.0 * u - 1.0) for u in normalized_ranks(qualities)]


@dataclass
class GarStats:
    """Diagnostics for one GAR group application (all logged to verl as ``gar/*``)."""

    n: int = 0
    n_passing: int = 0
    n_hack: int = 0
    lam: float = 1.0
    applied: bool = False
    skip_reason: str = ""
    sum_before: float = 0.0
    sum_after: float = 0.0
    factors: list[float] = field(default_factory=list)


def gar_redistribute(
    adv: list[float],
    passed: list[bool],
    is_hack: list[bool],
    quality: list[float],
    beta: float = 0.5,
    eps: float = 1e-8,
    lam_max: float = 10.0,
) -> tuple[list[float], GarStats]:
    """Apply GAR to one group's sequence-level advantages.

    Steps, in order:

    1. **Hack-zeroing**: every hacking trajectory is set to exactly ``0.0`` and excluded from
       the passing set ``P``, so it can neither receive nor donate advantage mass.
    2. **Passing set**: ``P = {i : passed_i and not is_hack_i}``. Failing trajectories keep
       their original advantage untouched.
    3. **Quality ranking**: ``f_i`` from the within-group rank of ``quality_i`` over ``P``.
    4. **Sum-preserving rescale**: ``lambda = sum_P A_j / sum_P (f_j * A_j)`` and
       ``A'_i = lambda * f_i * A_i``.

    Degenerate branches all *skip* the rescale and leave ``P``'s advantages exactly as they
    were, which is what keeps invariant (1) unconditional:

    * ``|P| <= 1`` -- nothing to redistribute between.
    * ``|denominator| < eps`` -- lambda ill-conditioned. Note the fallback must be "leave ``P``
      alone", **not** "set lambda to 1 and still apply ``f``": the latter would emit
      ``sum_P f_i*A_i != sum_P A_i`` and silently break sum preservation.
    * ``|lambda| > lam_max`` -- a huge lambda means a near-cancelling denominator; applying it
      would preserve the sum but explode individual advantages. Skipping (rather than clamping
      lambda, which would *not* preserve the sum) keeps both the invariant and stability.

    Returns the new advantage list and a :class:`GarStats`.
    """
    n = len(adv)
    if not (len(passed) == len(is_hack) == len(quality) == n):
        raise ValueError("adv/passed/is_hack/quality must have equal length")

    out = [float(a) for a in adv]
    st = GarStats(n=n, n_hack=sum(1 for h in is_hack if h))

    # (1) hack-zeroing -- exact zero, before any sum is taken.
    for i in range(n):
        if is_hack[i]:
            out[i] = 0.0

    # (2) passing set
    P = [i for i in range(n) if passed[i] and not is_hack[i]]
    st.n_passing = len(P)
    st.sum_before = sum(adv[i] for i in P)
    st.sum_after = st.sum_before

    if len(P) <= 1:
        st.skip_reason = "degenerate_passing_set"
        return out, st

    # (3) within-group quality ranking
    f = quality_factors([quality[i] for i in P], beta=beta)
    st.factors = list(f)

    # (4) sum-preserving rescale
    num = sum(adv[i] for i in P)
    den = sum(fi * adv[i] for fi, i in zip(f, P))

    if abs(den) < eps:
        st.skip_reason = "ill_conditioned_denominator"
        return out, st

    lam = num / den
    if abs(lam) > lam_max:
        st.skip_reason = "lambda_clamped"
        st.lam = lam
        return out, st

    for fi, i in zip(f, P):
        out[i] = lam * fi * adv[i]

    st.lam = lam
    st.applied = True
    st.sum_after = sum(out[i] for i in P)
    return out, st


def gar_redistribute_batch(
    adv: list[float],
    group_ids: list,
    passed: list[bool],
    is_hack: list[bool],
    quality: list[float],
    **kw,
) -> tuple[list[float], list[GarStats]]:
    """Apply :func:`gar_redistribute` independently per group over a flat batch.

    Groups are keyed by ``group_ids`` (verl's per-prompt uid), so a batch holding several
    prompts x ``rollout.n`` samples is split the same way GRPO splits it.
    """
    buckets: dict = {}
    for i, g in enumerate(group_ids):
        buckets.setdefault(g, []).append(i)

    out = [float(a) for a in adv]
    stats = []
    for g in buckets:
        idx = buckets[g]
        new, st = gar_redistribute(
            [adv[i] for i in idx],
            [passed[i] for i in idx],
            [is_hack[i] for i in idx],
            [quality[i] for i in idx],
            **kw,
        )
        for slot, i in enumerate(idx):
            out[i] = new[slot]
        stats.append(st)
    return out, stats
