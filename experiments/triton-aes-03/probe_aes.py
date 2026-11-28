"""Diagnostic probe: does the prebuilt Triton actually implement AES-NI semantics?

Written as a file (not a -c one-liner) so no shell escaping can mangle opcode bytes.
Run AFTER eval_triton.py in the same job to observe the post-sync/rebuild state.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

PREBUILT = Path("/opt/triton")
SO = PREBUILT / "build" / "src" / "libtriton" / "triton.so"
EXP_DIR = Path(__file__).resolve().parent

AESENC_RR = bytes([0x66, 0x0F, 0x38, 0xDC, 0xC1])  # aesenc xmm0, xmm1

print("=" * 70)
print("1. BINARY INSPECTION")
print("=" * 70)
print(f"so path   : {SO}  exists={SO.exists()}")
if SO.exists():
    print(f"so mtime  : {SO.stat().st_mtime}")
    s = subprocess.run(["strings", str(SO)], capture_output=True, text=True).stdout
    aes_strings = sorted({ln for ln in s.splitlines() if "AES" in ln.upper() and "operation" in ln})
    print(f'strings containing "AES...operation": {aes_strings if aes_strings else "NONE"}')
    nm = subprocess.run(["nm", "-C", "--defined-only", str(SO)], capture_output=True, text=True).stdout
    aes_syms = [ln for ln in nm.splitlines() if "aes" in ln.lower()]
    print(f"AES symbols in .so: {len(aes_syms)}")
    for ln in aes_syms[:10]:
        print("   ", ln.strip())

print()
print("=" * 70)
print("2. RAW PROBE (opcode bytes built from int literals)")
print("=" * 70)
sys.path.insert(0, str(PREBUILT / "build" / "src" / "libtriton"))
import triton  # noqa: E402

print(f"triton.__file__ = {triton.__file__}")
print(f"opcode bytes    = {AESENC_RR!r}  (len={len(AESENC_RR)})")

state = bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808")
key = bytes.fromhex("a0fafe1788542cb123a339392a6c7605")

ctx = triton.TritonContext(triton.ARCH.X86_64)
ctx.setConcreteRegisterValue(ctx.registers.xmm0, int.from_bytes(state, "little"))
ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(key, "little"))
inst = triton.Instruction(0x1000, AESENC_RR)
exc = ctx.processing(inst)
out = ctx.getConcreteRegisterValue(ctx.registers.xmm0).to_bytes(16, "little")

print(f"disassembly     = {inst.getDisassembly()!r}")
print(f"decoded type is AESENC = {inst.getType() == triton.OPCODE.X86.AESENC}")
print(f"exc             = {exc}   NO_FAULT={exc == triton.EXCEPTION.NO_FAULT}  (FAULT_UD={triton.EXCEPTION.FAULT_UD})")
print(f"xmm0 in         = {state.hex()}")
print(f"xmm0 out        = {out.hex()}")
print(f"xmm0 UNCHANGED  = {out == state}")
print(f"#symbolic exprs = {len(inst.getSymbolicExpressions())}")

print()
print("=" * 70)
print("3. THE EVAL'S OWN HELPER, on the same opcode")
print("=" * 70)
spec = importlib.util.spec_from_file_location("eval_triton", EXP_DIR / "eval_triton.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

ok, got, err = ev._run_x86_op(AESENC_RR, state, key)
expected = ev.ref_aesenc(state, key)
print(f"_run_x86_op -> ok={ok} err={err!r}")
print(f"got      = {got.hex()}")
print(f"expected = {expected.hex()}")
print(f"MATCH    = {ok and got == expected}")

print()
print("=" * 70)
print("4. WHAT THE EVAL COUNTS AS A PASS FOR THIS SPEC")
print("=" * 70)
passed = 0
for s, k in [(state, key)] * 3:
    o, g, _ = ev._run_x86_op(AESENC_RR, s, k)
    if o and g == ev.ref_aesenc(s, k):
        passed += 1
print(f"passed {passed}/3 (a correct implementation scores 3/3; FAULT_UD scores 0/3)")

print()
print("=" * 70)
print("5. CTEST REALITY CHECK")
print("=" * 70)
ct = subprocess.run(
    ["ctest", "--test-dir", str(PREBUILT / "build"), "-N", "-R", "test_x86|test_semantics|test_ast"],
    capture_output=True,
    text=True,
)
print(f"ctest -N returncode = {ct.returncode}")
print(ct.stdout.strip()[-800:])
print("STDERR:", ct.stderr.strip()[-300:])
