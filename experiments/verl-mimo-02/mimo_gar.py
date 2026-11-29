"""MiMo-V2.6 style **GAR** (Group Advantage Reshaping) advantage estimator for verl.

Registered into verl's advantage-estimator registry under the name ``mimo_gar``
so it can be selected with ``algorithm.adv_estimator=mimo_gar``. verl 0.9.1 has
an explicit generic path for this: ``compute_advantage()`` falls through to
``core_algos.get_adv_estimator_fn(adv_estimator)`` for any name that is not one
of its built-in enum members, so no monkey-patching is required -- the estimator
just has to be *registered in the driver process* before the first training
step (see ``main_mimo_ppo.py``).

--------------------------------------------------------------------------
WHY: the binary-reward plateau this is meant to beat
--------------------------------------------------------------------------
GRPO's advantage is a within-group z-score of the outcome reward::

    A_i = (r_i - mean(r_g)) / std(r_g)

With a **binary** reward r in {0, 1} this is degenerate whenever a group is
unanimous: if all `n` samples of a prompt fail (r all 0) or all pass (r all 1),
then std = 0 and every advantage is 0 -- the prompt contributes **no gradient at
all** despite having cost `n` full rollouts. On a fixed task set the model
quickly reaches the regime where most groups are unanimous, so the useful
gradient signal per step collapses. That is the plateau.

MiMo-V2.6 attacks it from both sides:

* **GRS** (the reward side, implemented in ``mimo_reward.compute_score_grs``):
  replace the binary reward with the composite ``r_grs = R_test * S_sol * S_beh``.
  An all-passing group is no longer unanimous, because its members still differ
  in craftsmanship (``S_sol``) and conciseness (``S_beh``) -- so it keeps
  producing gradient, now pointed at *cleaner and shorter* correct solutions.

* **GAR** (the advantage side, this file): reshape the within-group advantage
  with a tempered softmax so that how sharply credit concentrates on the best
  members of a group becomes a tunable knob rather than being fixed to the
  z-score's linear-in-reward shape.

--------------------------------------------------------------------------
THE GAR ESTIMATOR
--------------------------------------------------------------------------
For a group with scalar outcome rewards ``r_1..r_n`` and temperature
``tau = 1 / sharpness``::

    p   = softmax(r / tau)        # within the group
    a_i = n * p_i - 1             # exactly zero-mean:  sum_i a_i = n*1 - n = 0
    A_i = a_i / (std(a) + eps)    # scale normalisation

Two properties make this a safe, principled generalisation rather than a
heuristic:

1. **It is exactly zero-mean by construction.** ``sum_i p_i = 1`` for a softmax,
   so ``sum_i a_i = n * 1 - n = 0`` identically -- no reliance on a subtracted
   sample mean. The group baseline stays unbiased for any ``tau``.

2. **It contains GRPO as a limit.** For large ``tau``,
   ``exp(r_i/tau) ~ 1 + r_i/tau``, so
   ``p_i ~ (1/n)(1 + (r_i - rbar)/tau)`` and therefore
   ``a_i ~ (r_i - rbar)/tau``. After the std normalisation the ``1/tau`` cancels
   and ``A_i`` is **identically GRPO's z-score**. So ``sharpness -> 0`` recovers
   the GRPO baseline exactly, and any gain measured at sharpness > 0 is
   attributable to reshaping alone. (``test_mimo_gar.py`` asserts this
   numerically against verl's own ``compute_grpo_outcome_advantage``.)

   In the other direction ``tau -> 0`` sends ``p`` to a one-hot on the group's
   argmax, concentrating all positive advantage on the single best sample --
   i.e. best-of-n / RAFT-style behaviour. ``sharpness`` therefore interpolates
   GRPO <-> best-of-n, which is exactly the axis worth tuning.

Degenerate groups (all rewards equal, or n == 1) give ``a == 0`` and
``std(a) == 0``; they are explicitly zeroed instead of dividing by ~0, matching
GRPO's behaviour so the comparison stays apples-to-apples.
"""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch

from verl.trainer.ppo import core_algos

# Default knobs. Overridable per-run from the environment, which is the robust
# channel here: the estimator is called from verl's driver process, which
# inherits this process's env, whereas threading a brand-new key through
# hydra's struct-mode AlgoConfig would need schema surgery.
DEFAULT_SHARPNESS = 2.0
DEFAULT_EPS = 1e-6

# Per-call diagnostics. verl's estimator contract returns only
# (advantages, returns), so there is nowhere to hand metrics back -- we print a
# parseable line instead and `train_verl_mimo.py` scrapes it into the learning
# curve. This is also how we measure the plateau mechanism directly:
# `zero_adv_groups` is the count of unanimous (gradient-free) groups per step.
_CALLS = 0


def _gar_sharpness() -> float:
    return float(os.environ.get("MIMO_GAR_SHARPNESS", DEFAULT_SHARPNESS))


def gar_reshape(rewards: torch.Tensor, sharpness: float, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Core GAR reshaping for ONE group of scalar rewards. Pure, unit-tested.

    Args:
        rewards: shape (n,) scalar outcome rewards for one group.
        sharpness: 1/tau. 0 => GRPO z-score limit; large => best-of-n.
    Returns:
        shape (n,) zero-mean, unit-std reshaped advantages (all-zero if the
        group is unanimous or n == 1).
    """
    n = rewards.numel()
    if n <= 1:
        return torch.zeros_like(rewards)

    # Unanimous group: no within-group signal exists at any temperature.
    if bool(torch.all(rewards == rewards[0])):
        return torch.zeros_like(rewards)

    if sharpness <= 0.0:
        # Exact GRPO z-score (the tau -> inf limit), computed directly to avoid
        # dividing by tau = inf.
        a = rewards - rewards.mean()
    else:
        tau = 1.0 / sharpness
        # softmax over r/tau, numerically stabilised by the max subtraction.
        logits = rewards / tau
        p = torch.softmax(logits - logits.max(), dim=-1)
        a = n * p - 1.0

    # NOTE: `unbiased=True` (the torch default) is deliberate -- it matches the
    # `torch.std` verl uses inside `compute_grpo_outcome_advantage`. Matching the
    # convention is what makes the sharpness->0 limit equal GRPO *exactly*
    # rather than off by a constant sqrt((n-1)/n) per-group factor.
    std = a.std(unbiased=True)
    if not torch.isfinite(std) or float(std) < eps:
        return torch.zeros_like(a)
    return a / (std + eps)


@core_algos.register_adv_est("mimo_gar")
def compute_mimo_gar_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = DEFAULT_EPS,
    norm_adv_by_std_in_grpo: bool = True,
    config=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAR advantage. Signature mirrors ``compute_grpo_outcome_advantage``.

    ``**kwargs`` is deliberate: verl's generic estimator branch assembles an
    ``adv_kwargs`` dict and some keys are version-dependent, so we accept and
    ignore anything extra rather than breaking on an unexpected key.
    """
    global _CALLS
    _CALLS += 1

    sharpness = _gar_sharpness()
    if config is not None:
        try:  # AlgoConfig is DictConfig-like; tolerate it not having the key.
            v = config.get("gar_sharpness", None)
            if v is not None:
                sharpness = float(v)
        except Exception:
            pass

    # Outcome reward per sequence (token_level_rewards holds the scalar on the
    # final response token, so the sum is the sequence reward).
    scores = token_level_rewards.sum(dim=-1)

    id2idx: dict[object, list[int]] = defaultdict(list)
    for i in range(scores.shape[0]):
        id2idx[index[i]].append(i)

    seq_adv = torch.zeros_like(scores)
    n_zero_groups = 0
    group_sizes = []
    with torch.no_grad():
        for _uid, idxs in id2idx.items():
            sel = torch.tensor(idxs, device=scores.device, dtype=torch.long)
            shaped = gar_reshape(scores[sel], sharpness, epsilon)
            seq_adv[sel] = shaped
            group_sizes.append(len(idxs))
            if float(shaped.abs().max()) == 0.0:
                n_zero_groups += 1

    n_groups = len(id2idx)
    print(
        f"[gar] call:{_CALLS} sharpness:{sharpness:.4f} n_groups:{n_groups} "
        f"group_size:{int(np.mean(group_sizes)) if group_sizes else 0} "
        f"zero_adv_groups:{n_zero_groups} "
        f"zero_adv_group_frac:{(n_zero_groups / max(1, n_groups)):.4f} "
        f"score_mean:{float(scores.mean()):.4f} score_std:{float(scores.std()):.4f} "
        f"adv_absmean:{float(seq_adv.abs().mean()):.4f}",
        flush=True,
    )

    # Broadcast the sequence-level advantage across the response tokens, which
    # is what GRPO-family estimators in verl return.
    advantages = seq_adv.unsqueeze(-1) * response_mask
    return advantages, advantages
