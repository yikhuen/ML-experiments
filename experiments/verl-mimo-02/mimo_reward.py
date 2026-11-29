"""verl custom reward function over the `mimo_envs.py` verifiable coding tasks.

Loaded by verl through::

    custom_reward_function.path=<this file>
    custom_reward_function.name=compute_score

verl's reward manager calls it once per rollout with keyword arguments
(see verl/experimental/reward_loop/reward_manager/naive.py)::

    compute_score(data_source=..., solution_str=..., ground_truth=..., extra_info=...)

STEP 1 IS A BINARY-REWARD BASELINE. The returned ``score`` is exactly the
pass/fail test reward ``R_test`` in {0.0, 1.0} that `mimo_envs.verify_rollout`
computes (it already zeroes out reward-hacking completions). The MiMo
craftsmanship terms (S_sol, S_beh) and the composite r_grs are returned
alongside purely as *logged diagnostics* -- they do not shape the gradient
here. That is deliberate: it gives the binary-reward plateau that GRS/GAR in
step 2 has to beat, and it records the craftsmanship signal from step 1 so the
two runs are directly comparable.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The reward function is imported inside Ray worker processes whose sys.path
# does not necessarily include this experiment directory.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mimo_envs  # noqa: E402

# task_id -> task dict, built once per worker process.
_TRAIN, _VAL = mimo_envs.get_splits()
_TASKS: dict[str, dict] = {t["task_id"]: t for t in (_TRAIN + _VAL)}


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: str | None = None,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """Score one rollout. ``ground_truth`` carries the `mimo_envs` task_id."""
    task_id = ground_truth
    if task_id is None and extra_info:
        task_id = extra_info.get("task_id")

    task = _TASKS.get(task_id) if task_id else None
    if task is None:
        # Never raise inside the reward path: a bad row would kill the whole run.
        return {"score": 0.0, "r_test": 0.0, "unknown_task": 1.0}

    sc = mimo_envs.verify_rollout(task, solution_str)

    # Keep every returned value numeric -- verl aggregates reward_extra_info
    # into training metrics, and non-numeric entries (e.g. the `err` string)
    # break that aggregation.
    return {
        "score": float(sc["r_test"]),  # binary {0,1} -> the training signal
        "r_test": float(sc["r_test"]),
        "partial_test": float(sc["partial_test"]),
        "s_sol": float(sc["s_sol"]),
        "s_beh": float(sc["s_beh"]),
        "r_grs": float(sc["r_grs"]),
        "is_hack": float(bool(sc["is_hack"])),
        "passed": float(bool(sc["passed"])),
        "unknown_task": 0.0,
    }
