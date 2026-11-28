"""Rebuild the overlaid Triton tree and run the real upstream unittest suite.

eval_triton.py's ctest filter (`test_x86|test_aarch64|test_semantics|test_memory`)
matches none of the registered ctest names (test-python, AstLifetime, Unicorn*),
so its `ctest_ok` is vacuous. This helper runs the actual Python unittests that
`ctest -R test-python` would run, optionally restricted to given module names.

Usage (from repo root):
  python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-bug-02/run_upstream_tests.py [module ...]"
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
TRITON_SRC = EXP_DIR / "triton_src"
PREBUILT = Path(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton"))
TESTS_DIR = TRITON_SRC / "src" / "testers" / "unittests"


def main() -> int:
    sync_py = Path.cwd() / "_sync_triton.py"
    if sync_py.exists():
        p = subprocess.run([sys.executable, str(sync_py), str(TRITON_SRC)], capture_output=True, text=True)
        if p.returncode != 0:
            print("SYNC FAILED:\n", p.stderr)
            return 1
    p = subprocess.run(["ninja", "-C", str(PREBUILT / "build")], capture_output=True, text=True)
    if p.returncode != 0:
        print("BUILD FAILED:\n", (p.stdout + p.stderr)[-4000:])
        return 1

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PREBUILT / "build" / "src" / "libtriton")
    modules = sys.argv[1:]
    if modules:
        cmd = [sys.executable, "-m", "unittest", "-v", *modules]
    else:
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(TESTS_DIR)]
    t = subprocess.run(cmd, cwd=str(TESTS_DIR), env=env, capture_output=True, text=True, timeout=840)
    out = t.stdout + "\n" + t.stderr
    # Print failures in full but keep the passing noise short.
    lines = out.splitlines()
    keep = [l for l in lines if not l.rstrip().endswith("... ok")]
    print("\n".join(keep)[-15000:])
    # Compact, untruncated list of every non-passing test for before/after diffs.
    bad = sorted({l.strip() for l in lines if l.startswith(("ERROR: ", "FAIL: "))})
    print("=== NON-PASSING TESTS ===")
    print("\n".join(bad) if bad else "(none)")
    print(f"unittest returncode: {t.returncode}")
    return t.returncode


if __name__ == "__main__":
    raise SystemExit(main())
