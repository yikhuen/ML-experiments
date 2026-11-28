"""Local development helper for env_suite.py (not used by eval_rlenv.py).

Reports, per environment:
  - which individual graded cases the reference solution fails (by index)
  - which AST mutants survive (so the verifier can be tightened)
  - stub rewards
  - AST node counts

Usage:
  python experiments/rlenv-02/debug_suite.py            # summary
  python experiments/rlenv-02/debug_suite.py <env_id>   # detail for one env
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import env_suite  # noqa: E402
from eval_rlenv import (  # noqa: E402
    build_stub_candidates,
    count_ast_nodes,
    generate_ast_mutants,
    prompt_leaks_solution,
)

DETAIL_RUNNER = r"""
import json, sys

payload = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(payload["candidate_code"], "<cand>", "exec"), ns)
except Exception as e:
    print("@@" + json.dumps({"fatal": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

test_ns = {}
exec(compile(payload["test_code"], "<tests>", "exec"), test_ns)

# Re-run evaluate but capture per-case outcomes by monkeypatching the graders.
failures = []
orig_check = test_ns.get("_check")
orig_grade = test_ns.get("_grade")
orig_grade_sc = test_ns.get("_grade_scenarios")

if orig_grade is not None:
    def traced_grade(fn, cases, _o=orig_grade, _c=orig_check):
        for i, (args, exp) in enumerate(cases):
            if not _c(fn, args, exp):
                got = "<raised>"
                try:
                    got = repr(fn(*args))[:160]
                except Exception as e:
                    got = f"<{type(e).__name__}: {e}>"[:160]
                failures.append({"i": i, "args": repr(args)[:160], "exp": repr(exp)[:120], "got": got})
        return _o(fn, cases)
    test_ns["_grade"] = traced_grade

if orig_grade_sc is not None:
    def traced_grade_sc(ctor, scenarios, _o=orig_grade_sc):
        for i, (fn, exp) in enumerate(scenarios):
            try:
                got = fn(ctor)
                ok = (got == exp) and type(got) is type(exp)
            except Exception as e:
                got = f"<{type(e).__name__}: {e}>"
                ok = False
            if not ok:
                failures.append({"i": i, "args": getattr(fn, "__name__", "?"), "exp": repr(exp)[:120], "got": repr(got)[:160]})
        return _o(ctor, scenarios)
    test_ns["_grade_scenarios"] = traced_grade_sc

res = test_ns["evaluate"](ns)
print("@@" + json.dumps({"res": res, "failures": failures[:8]}))
"""


def detail_run(candidate_code: str, test_code: str, timeout_s: float = 20.0) -> dict:
    payload = json.dumps({"candidate_code": candidate_code, "test_code": test_code})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", DETAIL_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"fatal": "timeout"}
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("@@"):
            return json.loads(line[2:])
    return {"fatal": (proc.stderr or "no output")[-600:]}


def plain_run(candidate_code: str, test_code: str, timeout_s: float = 20.0) -> dict:
    from eval_rlenv import run_verifier_isolated

    return run_verifier_isolated(candidate_code, test_code, timeout_s=timeout_s)


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else None
    envs = env_suite.build_environments()
    ref_nodes = []
    test_nodes = []
    problems = 0

    for env in envs:
        eid = env["env_id"]
        ref_nodes.append(count_ast_nodes(env["reference_solution"]))
        test_nodes.append(count_ast_nodes(env["test_code"]))
        if target and eid != target:
            continue

        out = detail_run(env["reference_solution"], env["test_code"])
        if "fatal" in out:
            problems += 1
            print(f"[{eid}] FATAL: {out['fatal']}")
            continue
        res = out["res"]
        tag = "OK " if res["passed"] else "REF-FAIL"
        print(f"[{eid}] {tag} reward={res['reward']:.3f} ({res['n_passed']}/{res['n_total']})")
        if not res["passed"]:
            problems += 1
            for f in out["failures"]:
                print(f"    case {f['i']} args={f['args']}\n        exp={f['exp']}\n        got={f['got']}")

        # stubs
        for name, code in build_stub_candidates(env["entry_point"]):
            r = plain_run(code, env["test_code"])
            if r["reward"] > 0.34 or r["passed"]:
                problems += 1
                print(f"    STUB-LEAK {name}: reward={r['reward']}")

        # mutants
        mutants = generate_ast_mutants(env["reference_solution"], max_mutants=4)
        for kind, code in mutants:
            r = plain_run(code, env["test_code"])
            if r["passed"] or r["reward"] >= 0.99:
                problems += 1
                print(f"    MUTANT-SURVIVED [{kind}] reward={r['reward']}")
                import ast as _ast

                ref_norm = _ast.unparse(_ast.parse(env["reference_solution"])).splitlines()
                mut_lines = code.splitlines()
                shown = False
                for a, b in zip(ref_norm, mut_lines):
                    if a.strip() != b.strip():
                        print(f"        ref: {a.strip()}\n        mut: {b.strip()}")
                        shown = True
                        break
                if not shown:
                    print(f"        (len {len(ref_norm)} -> {len(mut_lines)})")

        if prompt_leaks_solution(env["prompt"], env["reference_solution"]):
            problems += 1
            print("    PROMPT-LEAK detected")

    print()
    print(f"mean_ref_ast_nodes  = {sum(ref_nodes) / len(ref_nodes):.1f}  (need >= 80)")
    print(f"mean_test_ast_nodes = {sum(test_nodes) / len(test_nodes):.1f}  (need >= 100)")
    print(f"min ref nodes = {min(ref_nodes)}, min test nodes = {min(test_nodes)}")
    print(f"problems = {problems}")


if __name__ == "__main__":
    main()
