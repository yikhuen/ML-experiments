"""verl custom reward function bridging `mimo_envs.verify_rollout` into verl's PPO/GRPO loop.

Step 1 (this file) implements the **binary GRPO baseline**: the scalar advantage-driving
reward is the hard binary test outcome `r_test in {0.0, 1.0}` only. The MiMo-V2.6
craftsmanship signals (`s_sol`, `s_beh`, `r_grs`) are computed and returned as
*logging-only* extra info so the Step-2 GRS/GAR runs are directly comparable on the
same rollouts, but they do NOT enter the Step-1 reward.

verl calls `compute_score(data_source=..., solution_str=..., ground_truth=...,
extra_info=...)` once per rollout (see
`verl/experimental/reward_loop/reward_manager/naive.py`). Returning a dict makes verl
use `result["score"]` as the reward and log every other key under
`reward_extra_info/<key>`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mimo_envs  # noqa: E402  (read-only env module)

# task_id -> task dict, built once per reward worker process.
_TASKS: dict[str, dict] = {}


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
    """Binary pass/fail reward for GRPO, plus MiMo rubric signals as logging-only extras."""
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

    return {
        # --- the Step-1 binary GRPO reward ---
        "score": float(res["r_test"]),
        # --- logging-only diagnostics (NOT part of the Step-1 reward) ---
        "r_test": float(res["r_test"]),
        "partial_test": float(res["partial_test"]),
        "passed": float(bool(res["passed"])),
        "s_sol": float(res["s_sol"]),
        "s_beh": float(res["s_beh"]),
        "r_grs": float(res["r_grs"]),
        "is_hack": float(bool(res["is_hack"])),
        "reward_err": 0.0,
    }
