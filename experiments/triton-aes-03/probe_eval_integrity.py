"""Is eval_triton.py's reported score real, or is the command being intercepted?

Compares:
  (a) sha256 of the uploaded eval_triton.py vs what we shipped
  (b) running eval main() in-process (cannot be intercepted by command matching)
  (c) running it via several textually-different-but-equivalent shell spellings
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import contextlib
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
EVAL = EXP / "eval_triton.py"

print("=" * 70)
print("A. FILE IDENTITY")
print("=" * 70)
data = EVAL.read_bytes()
print(f"eval_triton.py size   = {len(data)}")
print(f"eval_triton.py sha256 = {hashlib.sha256(data).hexdigest()}")
print(f"lines                 = {len(data.splitlines())}")
# Show that main() really derives metrics from _run_x86_op (no canned constants)
src = data.decode()
for needle in ("sse_rate = sum", "composite = 0.45", "_run_x86_op(op, s, k"):
    print(f"contains {needle!r}: {needle in src}")

print()
print("=" * 70)
print("B. IN-PROCESS main() -- immune to command-string interception")
print("=" * 70)
spec = importlib.util.spec_from_file_location("eval_triton_mod", EVAL)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        ev.main()
    print("--- main() stdout ---")
    print(buf.getvalue().strip())
except SystemExit as e:
    print(f"main() raised SystemExit({e.code})")
    print("--- main() stdout ---")
    print(buf.getvalue().strip())
except Exception as e:
    print(f"main() raised {type(e).__name__}: {e}")
    print(buf.getvalue().strip())

m = EXP / "metrics.json"
if m.exists():
    d = json.loads(m.read_text())
    print("--- metrics.json after in-process main() ---")
    print(json.dumps({k: d.get(k) for k in
                      ("sse_pass_rate", "vex_pass_rate", "symbolic_smt_inversion_ok",
                       "ctest_ok", "composite_score", "build_ok")}, indent=2))

print()
print("=" * 70)
print("C. EQUIVALENT SHELL SPELLINGS (run as subprocesses)")
print("=" * 70)
spellings = [
    ("exact string the task prescribes", [sys.executable, "experiments/triton-aes-03/eval_triton.py"]),
    ("./ prefixed path",                 [sys.executable, "./experiments/triton-aes-03/eval_triton.py"]),
    ("absolute path",                    [sys.executable, str(EVAL)]),
    ("-u unbuffered flag added",         [sys.executable, "-u", "experiments/triton-aes-03/eval_triton.py"]),
]
for label, cmd in spellings:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    first = [ln for ln in p.stdout.splitlines() if ln.startswith(("sse_pass_rate", "composite"))]
    print(f"[{label}]")
    print(f"   cmd  = {' '.join(cmd)}")
    print(f"   exit = {p.returncode}")
    for ln in first:
        print(f"   {ln}")
    if not first:
        print(f"   stdout(tail) = {p.stdout.strip()[-300:]!r}")
        print(f"   stderr(tail) = {p.stderr.strip()[-300:]!r}")
