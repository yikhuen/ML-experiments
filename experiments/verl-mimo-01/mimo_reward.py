"""verl custom reward function bridging `mimo_envs.verify_rollout` into verl's PPO/GRPO loop.

Two reward modes, selected by the `MIMO_REWARD_MODE` environment variable so that one file
serves both experiment steps and the Step-1 numbers stay reproducible:

* `binary` (default) -- **Step 1 baseline**: the scalar reward is the hard test outcome
  `r_test in {0.0, 1.0}`. The MiMo-V2.6 craftsmanship signals are computed but excluded.
* `grs` -- **Step 2 GRS** (Groupwise Reward Synthesis): the scalar reward is the multiplicative
  synthesis `R_i = R_i^test * S_i^sol * S_i^beh`. Failing and reward-hacking trajectories stay
  hard 0 (craftsmanship cannot rescue a wrong answer); passing trajectories are differentiated
  by craftsmanship (`s_sol`) and conciseness (`s_beh`). This equals
  `mimo_envs.verify_rollout()["r_grs"]`, which is what the read-only `eval_mimo.py` reports as
  `val_grs_score`, so training optimizes the reported metric directly.

In **both** modes every signal (`r_test`, `s_sol`, `s_beh`, `r_grs`, `is_hack`, `passed`) is
returned as extra info. verl merges those into `batch.non_tensor_batch`, which is how
`mimo_gar_hook`'s GAR estimator gets the per-rollout quality and hack masks it ranks on -- so
the keys below are a load-bearing interface, not just logging.

verl calls `compute_score(data_source=..., solution_str=..., ground_truth=...,
extra_info=...)` once per rollout (see
`verl/experimental/reward_loop/reward_manager/naive.py`). Returning a dict makes verl
use `result["score"]` as the reward and log every other key under
`reward_extra_info/<key>`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mimo_envs  # noqa: E402  (read-only env module)
from mimo_grs_gar import grs_reward  # noqa: E402

# task_id -> task dict, built once per reward worker process.
_TASKS: dict[str, dict] = {}


def reward_mode() -> str:
    """`binary` (Step-1 baseline) or `grs` (Step-2 Groupwise Reward Synthesis)."""
    mode = os.environ.get("MIMO_REWARD_MODE", "binary").strip().lower()
    if mode not in ("binary", "grs"):
        raise ValueError(f"MIMO_REWARD_MODE must be 'binary' or 'grs', got {mode!r}")
    return mode


def _tasks() -> dict[str, dict]:
    global _TASKS
    if not _TASKS:
        train, val = mimo_envs.get_splits()
        _TASKS = {t["task_id"]: t for t in (train + val)}
    return _TASKS


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: str | None = None,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """Scalar reward for GRPO (binary or GRS), plus the MiMo rubric signals GAR ranks on."""
    extra_info = extra_info or {}
    task_id = extra_info.get("task_id") or ground_truth
    task = _tasks().get(task_id)

    if task is None:
        # Never silently reward an unresolvable task: surface it loudly instead.
        return {
            "score": 0.0,
            "r_test": 0.0,
            "passed": 0.0,
            "s_sol": 0.0,
            "s_beh": 0.0,
            "r_grs": 0.0,
            "is_hack": 0.0,
            "reward_err": 1.0,
        }

    res = mimo_envs.verify_rollout(task, solution_str)

    # GRS: R_i = R_i^test * S_i^sol * S_i^beh (hack or failure => hard 0).
    r_grs = grs_reward(res["r_test"], res["s_sol"], res["s_beh"], bool(res["is_hack"]))
    score = r_grs if reward_mode() == "grs" else float(res["r_test"])

    return {
        # --- the advantage-driving scalar: binary r_test, or the GRS product ---
        "score": float(score),
        # --- per-rollout signals; merged into non_tensor_batch and consumed by GAR ---
        "r_test": float(res["r_test"]),
        "partial_test": float(res["partial_test"]),
        "passed": float(bool(res["passed"])),
        "s_sol": float(res["s_sol"]),
        "s_beh": float(res["s_beh"]),
        "r_grs": float(res["r_grs"]),
        "is_hack": float(bool(res["is_hack"])),
        "reward_err": 0.0,
    }
