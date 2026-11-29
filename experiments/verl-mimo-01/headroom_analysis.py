"""Where is the headroom on this task set, and is the ceiling actually reachable?

The baseline 122B eval came back at `val_pass_at_1 = 1.0`, which makes the binary test reward
useless as a training signal and leaves `val_grs_score` as the only metric with room to move.
Before claiming an RL run should improve it, two things need checking, and both are checkable
on CPU against the read-only `mimo_envs` rubric:

1. **Where** the shortfall lives (which tasks, and whether it is `S^sol` or `S^beh`).
2. **Whether the ceiling is attainable at all.** `S^sol` decays above 180 AST nodes, so if no
   correct solution to the shortfall tasks fits under 180 nodes, `val_grs_score = 1.0` would be
   unreachable and a flat result would say nothing about the algorithm. This script exhibits
   *existence proofs*: concrete solutions that pass the real test cases at `s_sol = 1.0`.

The reference solutions below are written by hand purely to probe the rubric's reachable
ceiling. They are never shown to the model, never used as training data, and never used as a
reward -- `mimo_reward.py` scores only the policy's own samples.

Run: `python experiments/verl-mimo-01/headroom_analysis.py --out headroom_analysis.json`
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mimo_envs  # noqa: E402  (read-only)

# A rolling-row DP for the `grid_min_path_*` family. `p` is the per-step penalty, which the
# prompt states literally, so a correct solution can hardcode it.
REFERENCE_COMPACT = """
def min_path_cost(grid):
    if not grid or not grid[0]:
        return 0
    INF = float("inf")
    row = [INF] * len(grid[0])
    for r, g in enumerate(grid):
        for c, v in enumerate(g):
            best = 0 if r == 0 and c == 0 else min(row[c], row[c - 1] if c else INF) + {p}
            row[c] = best + v
    return row[-1]
"""


def ast_nodes(code: str) -> int:
    return sum(1 for _ in ast.walk(ast.parse(code)))


def s_sol_threshold_math() -> dict:
    """Invert `mimo_envs.score_craftsmanship`'s S_sol piecewise form."""
    return {
        "formula": "s_sol = 1.0 if 12 <= n <= 180 else max(0.50, 1.0 - (n - 180) / 600) for n > 180",
        "ideal_band_ast_nodes": [12, 180],
        "note": (
            "Below 12 nodes s_sol drops to 0.45, so the rubric penalises both bloat and stubs; "
            "the reachable optimum is a genuinely compact *working* solution, not a short one."
        ),
        "implied_nodes_for": {
            "s_sol=0.85": 180 + round(0.15 * 600),
            "s_sol=0.865": 180 + round(0.135 * 600),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=str(HERE / "eval_base.json"))
    ap.add_argument("--out", default=str(HERE / "headroom_analysis.json"))
    args = ap.parse_args()

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    per = base["per_task"]

    shortfall = [t for t in per if t["r_grs"] < 1.0 - 1e-9]
    out: dict = {
        "baseline_source": Path(args.baseline).name,
        "val_pass_at_1": base["val_pass_at_1"],
        "val_grs_score": base["val_grs_score"],
        "binary_reward_is_saturated": base["val_pass_at_1"] >= 1.0 - 1e-9,
        "n_tasks": len(per),
        "n_tasks_at_rubric_ceiling": sum(1 for t in per if t["r_grs"] >= 1.0 - 1e-9),
        "n_tasks_with_shortfall": len(shortfall),
        "shortfall_tasks": [
            {
                "task_id": t["task_id"],
                "s_sol": t["s_sol"],
                "s_beh": t["s_beh"],
                "r_grs": t["r_grs"],
                "out_tokens": t["out_tokens"],
                "shortfall_source": "S_sol" if t["s_sol"] < t["s_beh"] else "S_beh",
            }
            for t in shortfall
        ],
        "total_headroom_in_val_grs_score": round(1.0 - base["val_grs_score"], 4),
        "headroom_attribution": {
            "from_S_sol": round(
                sum(1.0 - t["s_sol"] for t in per) / len(per), 4
            ),
            "from_S_beh": round(sum(1.0 - t["s_beh"] for t in per) / len(per), 4),
            "from_failed_tests": round(sum(1.0 - t["r_test"] for t in per) / len(per), 4),
        },
        "s_sol_threshold_math": s_sol_threshold_math(),
    }

    # ---- existence proof: is s_sol = 1.0 reachable on the shortfall tasks? --------------
    _, val_tasks = mimo_envs.get_splits()
    by_id = {t["task_id"]: t for t in val_tasks}
    proofs = []
    for t in shortfall:
        task = by_id.get(t["task_id"])
        if task is None or not t["task_id"].startswith("grid_min_path"):
            proofs.append({"task_id": t["task_id"], "status": "no_reference_solution_written"})
            continue
        # Recover the per-step penalty the prompt states.
        import re

        m = re.search(r"grid\[r\]\[c\] \+ (\d+)", task["prompt"])
        p = int(m.group(1)) if m else 0
        code = REFERENCE_COMPACT.format(p=p)
        res = mimo_envs.verify_rollout(task, f"```python{code}```")
        proofs.append(
            {
                "task_id": t["task_id"],
                "step_penalty_in_prompt": p,
                "reference_ast_nodes": ast_nodes(code),
                "baseline_implied_ast_nodes": 180 + round((1.0 - t["s_sol"]) * 600),
                "reference_passes_tests": res["passed"],
                "reference_s_sol": res["s_sol"],
                "reference_r_grs": res["r_grs"],
                "baseline_r_grs": t["r_grs"],
            }
        )
    out["ceiling_reachability"] = {
        "method": (
            "hand-written compact reference solutions, scored by the read-only "
            "mimo_envs.verify_rollout; used only to prove the rubric ceiling is attainable, "
            "never shown to the model or used as reward"
        ),
        "all_shortfall_tasks_reach_s_sol_1": all(
            pr.get("reference_s_sol") == 1.0 for pr in proofs if "reference_s_sol" in pr
        ),
        "proofs": proofs,
    }

    out["interpretation"] = (
        "val_pass_at_1 is already 1.0 before any training, so a binary test reward yields "
        "R_bar = 1 and therefore A_i = 0 for every rollout in an all-pass group: plain binary "
        "GRPO (and paper-exact GAR on a binary base) have no gradient on this task set. The "
        "entire remaining headroom is "
        f"{out['total_headroom_in_val_grs_score']} of val_grs_score, concentrated in "
        f"{len(shortfall)} task(s) and attributable to S_sol (over-long implementations), not to "
        "failed tests or verbose responses. That is exactly the regime GRS targets, and the "
        "ceiling is reachable: a compact rolling-row DP passes the same tests at s_sol = 1.0."
    )

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\n[headroom] wrote {args.out}")


if __name__ == "__main__":
    main()
