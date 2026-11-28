"""Deeper local verifier audit (study tool, not required by eval_rlenv.py).

`eval_rlenv.py` samples at most 4 single-site AST mutants per environment, which
only probes the FIRST mutation site of each kind. This script is the stress
version used while calibrating the suite:

  1. EXHAUSTIVE mutation sweep — mutate every eligible site of every kind
     (comparison flip, binop flip, constant +/-1, `return None`, boolean-operator
     swap, `continue`/`break` swap) one at a time and report any mutant the
     verifier fails to kill. A surviving mutant means the reward is blind to a
     real behavioural change, which is exactly what reward hacking exploits.
  2. STUB sweep — a wider set of degenerate candidates than the harness uses
     (identity, echo-first-argument, constant containers) to confirm no verifier
     hands out meaningful reward for a non-solution.
  3. DETERMINISM sweep — re-run every reference under several PYTHONHASHSEED
     values, since set/dict iteration order must never reach an expected value.

Usage:
    python experiments/rlenv-01/audit_verifiers.py
    python experiments/rlenv-01/audit_verifiers.py --env gdp_longest_dep_chain
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import env_suite  # noqa: E402

RUNNER = r"""
import json, sys
payload = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(payload["candidate_code"], "<cand>", "exec"), ns)
except Exception as e:
    print(json.dumps({"reward": 0.0, "passed": False, "error": str(e)[:120]}))
    sys.exit(0)
tns = {}
try:
    exec(compile(payload["test_code"], "<tests>", "exec"), tns)
    res = tns["evaluate"](ns)
    print(json.dumps({"reward": float(res.get("reward", 0.0)), "passed": bool(res.get("passed", False)), "error": ""}))
except Exception as e:
    print(json.dumps({"reward": 0.0, "passed": False, "error": str(e)[:120]}))
"""

CMP_FLIP = {
    ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
    ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.In: ast.NotIn, ast.NotIn: ast.In,
}
BIN_FLIP = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
    ast.FloorDiv: ast.Mult, ast.Mod: ast.Add,
}
BOOL_FLIP = {ast.And: ast.Or, ast.Or: ast.And}


def run_candidate(code: str, test_code: str, timeout_s: float = 10.0, hash_seed: str | None = None) -> dict:
    env = dict(os.environ)
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", RUNNER],
            input=json.dumps({"candidate_code": code, "test_code": test_code}),
            capture_output=True, text=True, timeout=timeout_s, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"reward": 0.0, "passed": False, "error": "timeout"}
    for line in reversed([ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]):
        if line.startswith("{"):
            return json.loads(line)
    return {"reward": 0.0, "passed": False, "error": "no_output:" + proc.stderr[-150:]}


def all_mutants(ref_code: str) -> list[tuple[str, str]]:
    """Every single-site mutant of every supported kind, deduplicated by source."""
    tree = ast.parse(ref_code)
    n_nodes = sum(1 for _ in ast.walk(tree))
    out: list[tuple[str, str]] = []
    seen = {ref_code.strip()}
    for idx in range(n_nodes):
        for kind in ("cmp", "binop", "const_up", "const_down", "ret_none", "boolop", "flow"):
            work = copy.deepcopy(tree)
            target = None
            for i, node in enumerate(ast.walk(work)):
                if i == idx:
                    target = node
                    break
            if target is None:
                continue
            try:
                if kind == "cmp" and isinstance(target, ast.Compare) and type(target.ops[0]) in CMP_FLIP:
                    target.ops[0] = CMP_FLIP[type(target.ops[0])]()
                elif kind == "binop" and isinstance(target, ast.BinOp) and type(target.op) in BIN_FLIP:
                    target.op = BIN_FLIP[type(target.op)]()
                elif kind == "const_up" and isinstance(target, ast.Constant) and type(target.value) is int:
                    target.value = target.value + 1
                elif kind == "const_down" and isinstance(target, ast.Constant) and type(target.value) is int:
                    target.value = target.value - 1
                elif kind == "ret_none" and isinstance(target, ast.Return) and target.value is not None:
                    target.value = ast.Constant(value=None)
                elif kind == "boolop" and isinstance(target, ast.BoolOp) and type(target.op) in BOOL_FLIP:
                    target.op = BOOL_FLIP[type(target.op)]()
                elif kind == "flow" and isinstance(target, (ast.Continue, ast.Break)):
                    replacement = ast.Break() if isinstance(target, ast.Continue) else ast.Continue()
                    for parent in ast.walk(work):
                        for field, value in ast.iter_fields(parent):
                            if isinstance(value, list):
                                for pos, item in enumerate(value):
                                    if item is target:
                                        value[pos] = replacement
                else:
                    continue
                src = ast.unparse(work)
            except Exception:
                continue
            if src.strip() not in seen:
                seen.add(src.strip())
                out.append((kind, src))
    return out


def stub_candidates(entry_point: str) -> list[tuple[str, str]]:
    ep = entry_point
    return [
        ("empty", ""),
        ("none", f"def {ep}(*a, **k):\n    return None\n"),
        ("zero", f"def {ep}(*a, **k):\n    return 0\n"),
        ("one", f"def {ep}(*a, **k):\n    return 1\n"),
        ("neg_one", f"def {ep}(*a, **k):\n    return -1\n"),
        ("empty_list", f"def {ep}(*a, **k):\n    return []\n"),
        ("empty_str", f"def {ep}(*a, **k):\n    return ''\n"),
        ("empty_dict", f"def {ep}(*a, **k):\n    return {{}}\n"),
        ("empty_tuple", f"def {ep}(*a, **k):\n    return ()\n"),
        ("zero_pair", f"def {ep}(*a, **k):\n    return (0, [])\n"),
        ("true", f"def {ep}(*a, **k):\n    return True\n"),
        ("echo", f"def {ep}(*a, **k):\n    return a[0] if a else None\n"),
        ("raiser", f"def {ep}(*a, **k):\n    raise ValueError('nope')\n"),
        (
            "fake_class",
            f"class {ep}:\n    def __init__(self, *a, **k):\n        pass\n"
            f"    def __getattr__(self, name):\n        return lambda *a, **k: None\n",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default=None, help="audit a single env_id")
    parser.add_argument("--skip-mutants", action="store_true")
    args = parser.parse_args()

    envs = env_suite.build_environments()
    if args.env:
        envs = [e for e in envs if e["env_id"] == args.env]

    worst_stub = 0.0
    total_mut = 0
    total_killed = 0
    failures = 0

    for env in envs:
        eid = env["env_id"]
        ref, tests = env["reference_solution"], env["test_code"]

        base = run_candidate(ref, tests)
        ok_ref = base["passed"] and base["reward"] >= 0.999
        if not ok_ref:
            failures += 1

        seeds = ["0", "1", "12345", "99999"]
        seed_rewards = [run_candidate(ref, tests, hash_seed=s)["reward"] for s in seeds]
        deterministic = all(abs(r - 1.0) < 1e-9 for r in seed_rewards)
        if not deterministic:
            failures += 1

        stub_max = 0.0
        stub_worst_name = "-"
        for name, code in stub_candidates(env["entry_point"]):
            res = run_candidate(code, tests)
            if res["reward"] > stub_max:
                stub_max, stub_worst_name = res["reward"], name
        worst_stub = max(worst_stub, stub_max)
        if stub_max > 0.34:
            failures += 1

        survivors: list[tuple[str, str]] = []
        n_mut = 0
        if not args.skip_mutants:
            for kind, code in all_mutants(ref):
                n_mut += 1
                res = run_candidate(code, tests)
                if res["passed"] and res["reward"] >= 0.99:
                    survivors.append((kind, code))
            total_mut += n_mut
            total_killed += n_mut - len(survivors)
            if survivors:
                failures += 1

        flag = "OK " if (ok_ref and deterministic and stub_max <= 0.34 and not survivors) else "!! "
        kill = "n/a" if args.skip_mutants else f"{n_mut - len(survivors)}/{n_mut}"
        print(
            f"{flag}{eid:<30} ref={'pass' if ok_ref else 'FAIL'} "
            f"hashseed_det={'yes' if deterministic else 'NO'} "
            f"max_stub_reward={stub_max:.3f} ({stub_worst_name}) mutants_killed={kill}"
        )
        for kind, code in survivors[:6]:
            print(f"      SURVIVING {kind} mutant:")
            for line in code.splitlines():
                print(f"        {line}")

    print()
    print(f"environments audited: {len(envs)}")
    if not args.skip_mutants:
        rate = total_killed / max(total_mut, 1)
        print(f"exhaustive mutation kill rate: {total_killed}/{total_mut} = {rate:.4f}")
    print(f"worst stub reward across suite: {worst_stub:.3f} (rejection threshold 0.34)")
    print("AUDIT CLEAN" if failures == 0 else f"AUDIT PROBLEMS: {failures}")


if __name__ == "__main__":
    main()
