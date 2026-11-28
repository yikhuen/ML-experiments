"""Local dev helper (not used by eval_rlenv.py): fast reference/stub/timing check.

Runs each environment's reference solution through its own verifier in-process,
reports reward, per-case failures, wall time, and the reward that trivial stubs
would earn. Use this to iterate before the slower subprocess-isolated audit in
`eval_rlenv.py --static-only`.

  python experiments/rlenv-05/dev_check.py [env_id_substring ...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import env_suite  # noqa: E402

STUBS = {
    "empty": "",
    "none": "def {ep}(*a, **k):\n    return None\n",
    "zero": "def {ep}(*a, **k):\n    return 0\n",
    "list": "def {ep}(*a, **k):\n    return []\n",
    "str": "def {ep}(*a, **k):\n    return ''\n",
}


def run(code: str, test_code: str) -> dict:
    ns: dict = {}
    try:
        exec(compile(code, "<cand>", "exec"), ns)
    except Exception as exc:  # noqa: BLE001
        return {"reward": 0.0, "error": f"cand: {type(exc).__name__}: {exc}"}
    tns: dict = {}
    exec(compile(test_code, "<test>", "exec"), tns)
    try:
        res = tns["evaluate"](ns)
    except Exception as exc:  # noqa: BLE001
        return {"reward": 0.0, "error": f"test: {type(exc).__name__}: {exc}"}
    res.setdefault("error", "")
    return res


def main() -> int:
    wanted = sys.argv[1:]
    envs = env_suite.build_environments()
    bad = 0
    for env in envs:
        if wanted and not any(w in env["env_id"] for w in wanted):
            continue
        t0 = time.perf_counter()
        res = run(env["reference_solution"], env["test_code"])
        dt = time.perf_counter() - t0
        worst = 0.0
        worst_name = "-"
        for name, tpl in STUBS.items():
            sres = run(tpl.format(ep=env["entry_point"]), env["test_code"])
            if sres["reward"] > worst:
                worst = sres["reward"]
                worst_name = name
        flag = "OK " if res["reward"] >= 0.999 else "FAIL"
        stub_flag = "" if worst <= 0.34 else "  <<< STUB LEAK"
        print(
            f"{flag} {env['env_id']:<34} reward={res['reward']:.4f} "
            f"({res.get('n_passed')}/{res.get('n_total')}) ref_time={dt:6.2f}s "
            f"max_stub={worst:.3f} ({worst_name}){stub_flag}"
        )
        if res.get("error"):
            print(f"       error: {res['error']}")
        if res["reward"] < 0.999 or worst > 0.34:
            bad += 1
    print(f"\n{bad} environment(s) need attention")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
