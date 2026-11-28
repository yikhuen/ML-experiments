"""verl integration for MiMo-V2.6 **GAR**: registers a `grs_gar` advantage estimator.

Why a Ray worker setup hook
---------------------------
verl computes advantages inside the ``TaskRunner`` Ray actor (``ray_trainer.compute_advantage``
-> ``core_algos.ADV_ESTIMATOR_REGISTRY``), which is a *different process* from the launcher, and
the custom reward module is imported in the reward-loop workers rather than in the trainer. So
registering the estimator as an import side effect of the launcher or of ``mimo_reward.py``
would not make it visible where it is actually looked up.

Ray's ``runtime_env={"worker_process_setup_hook": "mimo_gar_hook.setup"}`` runs :func:`setup`
at startup in every Ray worker process, including the ``TaskRunner`` actor -- verified on the
8xH100 worker before wiring it in. :func:`setup` is idempotent and degrades to a no-op in
processes where verl is not importable (e.g. plain utility workers).

How GAR gets its per-rollout signals
------------------------------------
A registered estimator is only handed ``token_level_rewards``, ``response_mask``, ``index`` and
``config`` -- not the craftsmanship/hack signals GAR ranks on. But ``ray_trainer.fit()`` merges
the reward function's ``reward_extra_info`` into ``batch.non_tensor_batch`` *before* calling
``compute_advantage``, so :func:`setup` also installs a thin wrapper around
``compute_advantage`` that stashes that batch in a module-local context for the estimator to
read. Advantage computation is single-threaded on the driver ("compute advantages, executed on
the driver process"), so a module-local stash is safe; the wrapper rebuilds none of verl's
kwarg logic and falls through to the original function untouched.

GAR composes *on top of* verl's own GRPO advantages rather than reimplementing them, so a
GRS+GAR run differs from the Step-1 binary-GRPO baseline by exactly two things: the reward
(GRS) and the redistribution (GAR).
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

ADV_NAME = "grs_gar"

# Set by the compute_advantage wrapper, read by the estimator, in the same process+thread.
_CTX: dict = {}
_LOCK = threading.Lock()
_STATE = {"installed": False, "step": 0, "warned": False}


def _envf(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def gar_params() -> dict:
    """GAR hyperparameters (paper section 4.3.2), overridable via environment variables.

    ``lam_cap <= 0`` selects the paper's *uncapped* update, the one whose sum identity is exact.
    """
    cap = _envf("MIMO_GAR_LAM_CAP", 0.0)
    return {
        "f_min": _envf("MIMO_GAR_F_MIN", 0.5),
        "eps": _envf("MIMO_GAR_EPS", 1e-8),
        "lam_cap": None if cap <= 0 else cap,
        "recenter": os.environ.get("MIMO_GAR_RECENTER", "1") != "0",
    }


def gar_base() -> str:
    """Which reward forms ``A_i = R_i - R_bar``.

    * ``binary`` -- paper-exact Eq. (3): the hack-corrected binary test reward.
    * ``grs`` -- the GRS reward actually used by this run, i.e. the GRS+GAR composition. Needed
      because with a binary base an all-pass group has ``R_bar = 1`` and every advantage is 0,
      so GAR alone cannot differentiate it (the paper applies GRS and GAR to distinct task
      subsets instead of composing them).
    """
    base = os.environ.get("MIMO_GAR_BASE", "grs").strip().lower()
    if base not in ("binary", "grs"):
        raise ValueError(f"MIMO_GAR_BASE must be 'binary' or 'grs', got {base!r}")
    return base


def _cfg(config, key: str, default):
    if config is None:
        return default
    try:
        val = config.get(key, default) if hasattr(config, "get") else getattr(config, key, default)
    except Exception:
        return default
    return default if val is None else val


def setup() -> bool:
    """Register the `grs_gar` advantage estimator in this process. Idempotent."""
    with _LOCK:
        if _STATE["installed"]:
            return True
        try:
            import numpy as np
            import torch
            from verl.trainer.ppo import core_algos, ray_trainer
        except Exception as exc:  # not a trainer process -- nothing to do
            print(f"[gar_hook] verl not importable here ({type(exc).__name__}); skipping", flush=True)
            return False

        from mimo_grs_gar import gar_advantages_batch

        if ADV_NAME not in core_algos.ADV_ESTIMATOR_REGISTRY:

            @core_algos.register_adv_est(ADV_NAME)
            def compute_grs_gar_advantage(
                token_level_rewards,
                response_mask,
                index=None,
                config=None,
                **kwargs,
            ):
                """MiMo-V2.6 GAR advantages (paper section 4.3.2, Eq. 3).

                Computes ``A_i = R_i - R_bar`` from the hack-corrected reward and redistributes
                within each group's passing set, rather than post-processing verl's GRPO
                advantages: the paper's advantages are mean-subtracted only (no std
                normalization), so deriving them here keeps the implementation exact.
                """
                n = token_level_rewards.shape[0]
                seq_reward = token_level_rewards.sum(dim=-1)

                ntb = _CTX.get("non_tensor_batch")
                if ntb is None or "s_sol" not in ntb or "s_beh" not in ntb or "r_test" not in ntb:
                    if not _STATE["warned"]:
                        _STATE["warned"] = True
                        print(
                            "[GAR] WARNING: reward_extra_info (r_test/s_sol/s_beh/is_hack) "
                            "unavailable; falling back to plain GRPO advantages. "
                            "GAR is NOT active.",
                            flush=True,
                        )
                    return core_algos.compute_grpo_outcome_advantage(
                        token_level_rewards=token_level_rewards,
                        response_mask=response_mask,
                        index=index,
                        norm_adv_by_std_in_grpo=bool(
                            _cfg(config, "norm_adv_by_std_in_grpo", True)
                        ),
                    )

                def col(key, default=0.0):
                    if key not in ntb:
                        return [default] * n
                    return [float(x) for x in np.asarray(ntb[key]).reshape(-1)[:n]]

                r_test = col("r_test", 0.0)
                is_hack = [x >= 0.5 for x in col("is_hack", 0.0)]
                quality = [a * b for a, b in zip(col("s_sol", 1.0), col("s_beh", 1.0))]
                base = gar_base()
                rewards = None if base == "binary" else [float(x) for x in seq_reward.tolist()]

                gids = list(index) if index is not None else [0] * n
                new_seq, stats = gar_advantages_batch(
                    gids,
                    r_test,
                    is_hack,
                    quality,
                    rewards=rewards,
                    **gar_params(),
                )

                new_t = torch.tensor(
                    new_seq, dtype=token_level_rewards.dtype, device=token_level_rewards.device
                )
                adv_new = new_t.unsqueeze(-1) * response_mask

                # Per-step evidence that GAR actually fired, parsed out of the training log.
                _STATE["step"] += 1
                n_groups = len(stats)
                n_applied = sum(1 for s in stats if s.applied)
                # Drift is only meaningful where the sum identity is claimed, i.e. uncapped.
                drift = max(
                    (
                        abs(s.sum_after - s.sum_before)
                        for s in stats
                        if s.applied and s.sum_preserved
                    ),
                    default=0.0,
                )
                lams = [s.lam for s in stats if s.applied]
                skips: dict = {}
                for s in stats:
                    if not s.applied:
                        skips[s.skip_reason] = skips.get(s.skip_reason, 0) + 1
                print(
                    f"[GAR] call={_STATE['step']} base={base} groups={n_groups} "
                    f"applied={n_applied} capped={sum(1 for s in stats if s.lam_capped)} "
                    f"hacks_zeroed={sum(s.n_hack for s in stats)} "
                    f"passing={sum(s.n_passing for s in stats)}/{n} "
                    f"lam_mean={(sum(lams) / len(lams)) if lams else float('nan'):.4f} "
                    f"max_sum_drift={drift:.3e} skips={skips}",
                    flush=True,
                )
                return adv_new, adv_new

        # Forward the batch's non-tensor columns (which already carry reward_extra_info) to the
        # estimator, without touching verl's own kwarg construction.
        if not getattr(ray_trainer.compute_advantage, "_mimo_gar_wrapped", False):
            _orig = ray_trainer.compute_advantage

            def compute_advantage(data, *args, **kw):
                _CTX["non_tensor_batch"] = getattr(data, "non_tensor_batch", None)
                try:
                    return _orig(data, *args, **kw)
                finally:
                    _CTX.pop("non_tensor_batch", None)

            compute_advantage._mimo_gar_wrapped = True  # type: ignore[attr-defined]
            compute_advantage._mimo_gar_orig = _orig  # type: ignore[attr-defined]
            ray_trainer.compute_advantage = compute_advantage

        _STATE["installed"] = True
        print(f"[gar_hook] registered adv_estimator '{ADV_NAME}' params={gar_params()}", flush=True)
        return True


if os.environ.get("MIMO_GAR_AUTOSETUP") == "1":
    setup()
