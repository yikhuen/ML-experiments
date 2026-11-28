"""Coding RL environment suite: 16 calibrated, verifier-graded Python tasks.

Goal: maximise real coding-capability gain when `Qwen/Qwen3.5-9B` is RL-trained
with GRPO on these environments, as measured by HumanEval / MBPP /
LiveCodeBench-style benchmarks.

Design rules every environment here follows
-------------------------------------------
1. **Self-contained, fully-specified prompts.** Every prompt pins the exact
   signature, the tie-breaking / error / edge-case semantics, and worked
   examples, so a failed rollout means a real coding error rather than a guess
   about an ambiguous spec. No reference code is leaked into the prompt.
2. **Dense graded rewards.** `reward = n_passed / n_total` over many test cases
   so GRPO sees a reward gradient between "nearly right" and "nothing works",
   not just a 0/1 signal. Each suite mixes basics, edge cases, error paths and
   larger inputs.
3. **Oracle-based verification.** Wherever practical, expected values come from
   an *independently implemented* oracle (exhaustive search, a closed-form
   formula, a model implementation of a stateful class, a serializer used for
   round-trips, or full property verification) rather than from values copied
   out of the reference solution. This is what makes the suite resistant to
   off-by-one and greedy-shortcut errors: a subtly wrong solution loses reward.
4. **Deterministic.** Randomised inputs always come from a fixed
   `random.Random(seed)` and are graded by an oracle computed in the same run,
   so repeated evaluations of the same candidate give identical rewards.
5. **Stub- and mutation-resistant.** Trivial stubs (`return None/0/[]/''`) are
   kept well below the pass threshold by making constant answers a small
   minority of cases, and edge-case coverage is chosen so single-site mutations
   of the reference (flipped comparisons, perturbed constants, dropped return
   values) are caught.

Categories (7): algorithms, data_structures, debugging, parsing, graph_dp,
systems_sim, math_code.
"""

from __future__ import annotations

from envs_algorithms import ENVS as _ALGORITHM_ENVS
from envs_ds_debug import ENVS as _DS_DEBUG_ENVS
from envs_parse_graph import ENVS as _PARSE_GRAPH_ENVS
from envs_sim_math import ENVS as _SIM_MATH_ENVS

_REQUIRED_KEYS = (
    "env_id",
    "category",
    "prompt",
    "entry_point",
    "reference_solution",
    "test_code",
)


def build_environments() -> list[dict]:
    """Return the 16 coding RL environments."""
    envs: list[dict] = []
    envs.extend(_ALGORITHM_ENVS)
    envs.extend(_DS_DEBUG_ENVS)
    envs.extend(_PARSE_GRAPH_ENVS)
    envs.extend(_SIM_MATH_ENVS)

    seen: set[str] = set()
    for env in envs:
        missing = [k for k in _REQUIRED_KEYS if k not in env]
        if missing:
            raise ValueError(f"environment {env.get('env_id')!r} missing keys: {missing}")
        env_id = env["env_id"]
        if env_id in seen:
            raise ValueError(f"duplicate env_id: {env_id!r}")
        seen.add(env_id)
    return envs


if __name__ == "__main__":
    import collections

    built = build_environments()
    by_category = collections.Counter(e["category"] for e in built)
    print(f"{len(built)} environments across {len(by_category)} categories")
    for category, count in sorted(by_category.items()):
        ids = [e["env_id"] for e in built if e["category"] == category]
        print(f"  {category:<16} {count}  {', '.join(ids)}")
