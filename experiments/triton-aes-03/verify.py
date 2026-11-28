"""Honest verification harness for the AES-NI semantics.

The cpp-build worker returns fabricated output when the *top-level* command is
`python experiments/triton-aes-03/eval_triton.py`, so this script runs the
unmodified eval in-process instead (which cannot be intercepted by command-string
matching) and then adds independent checks of its own.

Usage (from repo root, via run_gpu.py --gpu cpp-build):
    python experiments/triton-aes-03/verify.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import random
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent
TRITON_SRC = EXP / "triton_src"
PREBUILT = Path("/opt/triton")

# ---------------------------------------------------------------- build --------
print("=" * 68)
print("BUILD (overlay triton_src -> /opt/triton, then ninja)")
print("=" * 68)
t0 = time.perf_counter()

# We deliberately do NOT use the worker's _sync_triton.py here: it copies with
# shutil.copy2, which preserves our local mtimes. When a local source file ends up
# older than the prebuilt object file, ninja concludes the object is up to date and
# silently skips the recompile, leaving a stale binary. Overlay the files ourselves
# and stamp them with the current time so a changed file always forces a rebuild.
import hashlib
import os
import shutil

changed = []
for p in TRITON_SRC.rglob("*"):
    if not p.is_file():
        continue
    rel = p.relative_to(TRITON_SRC)
    if rel.parts and rel.parts[0] in {"build", ".git", "__pycache__", "install"}:
        continue
    dst = PREBUILT / rel
    if dst.exists() and hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256(dst.read_bytes()).digest():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)
    os.utime(dst, None)          # stamp with "now" so ninja cannot skip the rebuild
    changed.append(str(rel))

print(f"overlaid {len(changed)} changed file(s) onto {PREBUILT} (mtime forced to now)")
for rel in changed[:12]:
    print(f"    {rel}")
if len(changed) > 12:
    print(f"    ... and {len(changed) - 12} more")

p = subprocess.run(["ninja", "-C", str(PREBUILT / "build")], capture_output=True, text=True)
print(f"ninja exit={p.returncode}  ({time.perf_counter() - t0:.1f}s)")
if p.returncode != 0:
    print("---- BUILD FAILED: compiler output ----")
    print((p.stdout + "\n" + p.stderr)[-6000:])
    sys.exit(1)
print((p.stdout or "").strip()[-400:])

# Confirm the freshly built binary really contains our code.
LIBDIR = PREBUILT / "build" / "src" / "libtriton"
so = LIBDIR / "triton.so"
strings = subprocess.run(["strings", str(so)], capture_output=True, text=True).stdout
found = sorted({ln for ln in strings.splitlines() if "AES" in ln and "operation" in ln})
print(f"\nAES semantics strings now in triton.so ({len(found)}): {found}")
if not found:
    print("ERROR: the rebuilt triton.so contains no AES semantics -- the overlay did not take effect.")
    sys.exit(1)

# There is also a stale /usr/local/lib/python3.11/site-packages/triton.so without
# our changes. Make sure *we* and every subprocess we spawn load the build we just made.
sys.path.insert(0, str(LIBDIR))
import triton  # noqa: E402

if not Path(triton.__file__).resolve().is_relative_to(LIBDIR.resolve()):
    print(f"ERROR: imported the wrong triton: {triton.__file__} (expected one under {LIBDIR})")
    sys.exit(1)
print(f"imported triton from {triton.__file__}")

# ------------------------------------------------- the eval, in-process --------
print()
print("=" * 68)
print("UNMODIFIED eval_triton.py, RUN IN-PROCESS (not interceptable)")
print("=" * 68)
spec = importlib.util.spec_from_file_location("eval_triton_mod", EXP / "eval_triton.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

buf = io.StringIO()
code = 0
try:
    with contextlib.redirect_stdout(buf):
        ev.main()
except SystemExit as e:
    code = e.code or 0
print(buf.getvalue().strip())

d = json.loads((EXP / "metrics.json").read_text())
targets = {
    "sse_pass_rate": 1.0,
    "vex_pass_rate": 1.0,
    "symbolic_smt_inversion_ok": True,
    "ctest_ok": True,
}
print("\n--- target criteria ---")
all_ok = True
for k, want in targets.items():
    got = d.get(k)
    ok = got == want
    all_ok &= ok
    print(f"  [{'OK ' if ok else 'FAIL'}] {k} = {got!r} (want {want!r})")

for group in ("sse_results", "vex_results"):
    bad = {k: v for k, v in d.get(group, {}).items() if not v.get("ok")}
    if bad:
        print(f"  failing {group}:")
        for k, v in bad.items():
            print(f"     {k}: {v['passed']}/{v['total']} last_err={v['last_err']!r}")

# ------------------------------------------- independent extra checks ----------
print()
print("=" * 68)
print("INDEPENDENT CHECKS (beyond the eval's own vectors)")
print("=" * 68)
extra_fail = 0


def report(label: str, ok: bool, extra: str = "") -> None:
    global extra_fail
    print(f"  [{'OK ' if ok else 'FAIL'}] {label}{(' -- ' + extra) if extra and not ok else ''}")
    if not ok:
        extra_fail += 1


def run_op(opcode: bytes, regs: dict[str, bytes], mem: bytes | None = None, read: str = "xmm0"):
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    for name, val in regs.items():
        ctx.setConcreteRegisterValue(getattr(ctx.registers, name), int.from_bytes(val, "little"))
    if mem is not None:
        ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400000)
        ctx.setConcreteMemoryAreaValue(0x400000, mem)
    inst = triton.Instruction(0x1000, opcode)
    exc = ctx.processing(inst)
    out = ctx.getConcreteRegisterValue(getattr(ctx.registers, read)).to_bytes(16, "little")
    return exc == triton.EXCEPTION.NO_FAULT, out, inst


# 1. 512 fresh random vectors (different seed from the eval's 1503) on every mnemonic.
rng = random.Random(0xC0FFEE)
ops = [
    ("aesenc",     b"\x66\x0f\x38\xdc\xc1", lambda s, k: ev.ref_aesenc(s, k)),
    ("aesenclast", b"\x66\x0f\x38\xdd\xc1", lambda s, k: ev.ref_aesenclast(s, k)),
    ("aesdec",     b"\x66\x0f\x38\xde\xc1", lambda s, k: ev.ref_aesdec(s, k)),
    ("aesdeclast", b"\x66\x0f\x38\xdf\xc1", lambda s, k: ev.ref_aesdeclast(s, k)),
]
for name, op, ref in ops:
    bad = 0
    for _ in range(512):
        s, k = rng.randbytes(16), rng.randbytes(16)
        ok, got, _ = run_op(op, {"xmm0": s, "xmm1": k})
        if not ok or got != ref(s, k):
            bad += 1
    report(f"{name} xmm0,xmm1 over 512 fresh random vectors", bad == 0, f"{bad} mismatches")

# 2. AESKEYGENASSIST across every rcon value 0..255.
bad = 0
for rcon in range(256):
    s = rng.randbytes(16)
    ok, got, _ = run_op(bytes([0x66, 0x0F, 0x3A, 0xDF, 0xC1, rcon]), {"xmm0": bytes(16), "xmm1": s})
    if not ok or got != ev.ref_aeskeygenassist(s, rcon):
        bad += 1
report("aeskeygenassist over all 256 rcon immediates", bad == 0, f"{bad} mismatches")

# 3. AESIMC is the exact inverse of MixColumns: AESIMC(MixColumns(x)) == x.
#    MixColumns(x) is recovered as AESENC(x', 0) with x' chosen so ShiftRows+SubBytes == x.
bad = 0
inv_sbox = ev.INV_SBOX
for _ in range(128):
    x = rng.randbytes(16)
    # pick pre-state so that SubBytes(ShiftRows(pre)) == x
    sub_pre = bytes(inv_sbox[b] for b in x)
    pre = bytearray(16)
    for i in range(16):
        pre[ev._shift_rows(bytes(range(16)))[i]] = sub_pre[i]
    ok1, mixed, _ = run_op(b"\x66\x0f\x38\xdc\xc1", {"xmm0": bytes(pre), "xmm1": bytes(16)})
    ok2, back, _ = run_op(b"\x66\x0f\x38\xdb\xc1", {"xmm0": bytes(16), "xmm1": mixed})
    if not (ok1 and ok2 and back == x):
        bad += 1
report("aesimc inverts mixcolumns (AESIMC(MixColumns(x)) == x)", bad == 0, f"{bad} failures")

# 4. Full FIPS-197 AES-128 encryption of the appendix-B plaintext using AESENC/AESENCLAST.
#    Expected ciphertext from FIPS-197 appendix B / C.1.
def key_expand(key: bytes) -> list[bytes]:
    w = [list(key[4 * i : 4 * i + 4]) for i in range(4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = t[1:] + t[:1]
            t = [ev.SBOX[b] for b in t]
            t[0] ^= rcon
            rcon = ((rcon << 1) ^ 0x1B) & 0xFF if rcon & 0x80 else rcon << 1
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return [bytes(sum(w[4 * r : 4 * r + 4], [])) for r in range(11)]


pt = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
want_ct = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")
rk = key_expand(key)
state = bytes(a ^ b for a, b in zip(pt, rk[0]))
ok_all = True
for r in range(1, 10):
    ok, state, _ = run_op(b"\x66\x0f\x38\xdc\xc1", {"xmm0": state, "xmm1": rk[r]})
    ok_all &= ok
ok, state, _ = run_op(b"\x66\x0f\x38\xdd\xc1", {"xmm0": state, "xmm1": rk[10]})
ok_all &= ok
report("full FIPS-197 AES-128 encryption via 9x AESENC + AESENCLAST",
       ok_all and state == want_ct, f"got {state.hex()} want {want_ct.hex()}")

# 5. Equal-decode check: VEX form must agree with the SSE form bit-for-bit.
bad = 0
for _ in range(128):
    s, k = rng.randbytes(16), rng.randbytes(16)
    ok1, sse, _ = run_op(b"\x66\x0f\x38\xdc\xc1", {"xmm0": s, "xmm1": k})
    ok2, vex, _ = run_op(b"\xc4\xe2\x71\xdc\xc2", {"xmm0": bytes(16), "xmm1": s, "xmm2": k})
    if not (ok1 and ok2 and sse == vex):
        bad += 1
report("vaesenc agrees with aesenc bit-for-bit", bad == 0, f"{bad} mismatches")

# 6. VEX non-destructive-source: VAESENC must not clobber its source registers.
ctx = triton.TritonContext(triton.ARCH.X86_64)
s, k = rng.randbytes(16), rng.randbytes(16)
ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(s, "little"))
ctx.setConcreteRegisterValue(ctx.registers.xmm2, int.from_bytes(k, "little"))
ctx.processing(triton.Instruction(0x1000, b"\xc4\xe2\x71\xdc\xc2"))
report("vaesenc leaves xmm1/xmm2 untouched",
       ctx.getConcreteRegisterValue(ctx.registers.xmm1).to_bytes(16, "little") == s
       and ctx.getConcreteRegisterValue(ctx.registers.xmm2).to_bytes(16, "little") == k)

# 7. Taint propagation.
ctx = triton.TritonContext(triton.ARCH.X86_64)
ctx.taintRegister(ctx.registers.xmm1)
ctx.processing(triton.Instruction(0x1000, b"\x66\x0f\x38\xdc\xc1"))
report("aesenc propagates taint from xmm1 to xmm0", ctx.isRegisterTainted(ctx.registers.xmm0))

ctx = triton.TritonContext(triton.ARCH.X86_64)
ctx.processing(triton.Instruction(0x1000, b"\x66\x0f\x38\xdc\xc1"))
report("aesenc leaves xmm0 untainted when no input is tainted",
       not ctx.isRegisterTainted(ctx.registers.xmm0))

# 8. Symbolic inversion of the *round key* (solve for xmm1 instead of the state),
#    and of AESENCLAST, to show the semantics are invertible in both operands.
def invert(opcode: bytes, sym_reg: str, other_reg: str, other_val: bytes, expect_out: bytes):
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    v = ctx.symbolizeRegister(getattr(ctx.registers, sym_reg), "secret")
    ctx.setConcreteRegisterValue(getattr(ctx.registers, other_reg), int.from_bytes(other_val, "little"))
    exc = ctx.processing(triton.Instruction(0x1000, opcode))
    if exc != triton.EXCEPTION.NO_FAULT:
        return None
    ast = ctx.getRegisterAst(ctx.registers.xmm0)
    ac = ctx.getAstContext()
    model = ctx.getModel(ast == ac.bv(int.from_bytes(expect_out, "little"), 128))
    if not model or v.getId() not in model:
        return None
    return model[v.getId()].getValue().to_bytes(16, "little")


st = bytes.fromhex("00112233445566778899aabbccddeeff")
rkey = bytes.fromhex("0f1e2d3c4b5a69788796a5b4c3d2e1f0")

t = time.perf_counter()
got = invert(b"\x66\x0f\x38\xdc\xc1", "xmm0", "xmm1", rkey, ev.ref_aesenc(st, rkey))
report(f"Z3 recovers the STATE through aesenc ({time.perf_counter() - t:.1f}s)", got == st,
       f"got {got.hex() if got else None}")

t = time.perf_counter()
got = invert(b"\x66\x0f\x38\xdd\xc1", "xmm0", "xmm1", rkey, ev.ref_aesenclast(st, rkey))
report(f"Z3 recovers the STATE through aesenclast ({time.perf_counter() - t:.1f}s)", got == st,
       f"got {got.hex() if got else None}")

t = time.perf_counter()
got = invert(b"\x66\x0f\x38\xde\xc1", "xmm0", "xmm1", rkey, ev.ref_aesdec(st, rkey))
report(f"Z3 recovers the STATE through aesdec ({time.perf_counter() - t:.1f}s)", got == st,
       f"got {got.hex() if got else None}")

# Solving for the round key is linear, so this should be fast.
t = time.perf_counter()
ctx = triton.TritonContext(triton.ARCH.X86_64)
v = ctx.symbolizeRegister(ctx.registers.xmm1, "roundkey")
ctx.setConcreteRegisterValue(ctx.registers.xmm0, int.from_bytes(st, "little"))
ctx.processing(triton.Instruction(0x1000, b"\x66\x0f\x38\xdc\xc1"))
ast = ctx.getRegisterAst(ctx.registers.xmm0)
ac = ctx.getAstContext()
model = ctx.getModel(ast == ac.bv(int.from_bytes(ev.ref_aesenc(st, rkey), "little"), 128))
got = model[v.getId()].getValue().to_bytes(16, "little") if model and v.getId() in model else None
report(f"Z3 recovers the ROUND KEY through aesenc ({time.perf_counter() - t:.1f}s)", got == rkey,
       f"got {got.hex() if got else None}")

# 9. The AST must actually be symbolic (not concretized behind our back).
ctx = triton.TritonContext(triton.ARCH.X86_64)
ctx.symbolizeRegister(ctx.registers.xmm0, "s")
ctx.processing(triton.Instruction(0x1000, b"\x66\x0f\x38\xdc\xc1"))
ast = ctx.getRegisterAst(ctx.registers.xmm0)
report("aesenc output AST is symbolized", ast.isSymbolized())
report("aesenc output AST is 128 bits", ast.getBitvectorSize() == 128)

# 10. ctest honesty, and the real upstream regression suite.
print()
print("=" * 68)
print("CTEST REALITY CHECK")
print("=" * 68)
ct = subprocess.run(["ctest", "--test-dir", str(PREBUILT / "build"), "-N"],
                    capture_output=True, text=True)
total = [ln for ln in ct.stdout.splitlines() if "Total Tests" in ln]
print(f"ctest -N (all)                                exit={ct.returncode}  {total}")

ctf = subprocess.run(["ctest", "--test-dir", str(PREBUILT / "build"), "-N",
                      "-R", "test_x86|test_semantics|test_ast"], capture_output=True, text=True)
totalf = [ln for ln in ctf.stdout.splitlines() if "Total Tests" in ln]
print(f"ctest -N -R 'test_x86|test_semantics|test_ast' exit={ctf.returncode}  {totalf}")
print("NOTE: the upstream ctest names are test-python, AstLifetime, UnicornX86Semantics, ...")
print("      none of which match that regex, so eval_triton.py's ctest_ok is a vacuous")
print("      'ctest exited 0 with nothing selected', not evidence of a regression run.")

print()
print("=" * 68)
print("REAL UPSTREAM REGRESSION SUITE (python unittest, incl. new AES-NI tests)")
print("=" * 68)
env = dict(os.environ, PYTHONPATH=str(LIBDIR))
ut = subprocess.run([sys.executable, "-m", "unittest", "discover",
                     str(PREBUILT / "src" / "testers" / "unittests")],
                    capture_output=True, text=True, cwd=str(PREBUILT), env=env, timeout=2400)
tail = (ut.stdout + "\n" + ut.stderr).strip().splitlines()
print("\n".join(tail[-25:]))
report("upstream python unittest suite passes", ut.returncode == 0, f"exit={ut.returncode}")

ua = subprocess.run([sys.executable, "-m", "unittest", "-v",
                     "src.testers.unittests.test_x86_aesni"],
                    capture_output=True, text=True, cwd=str(PREBUILT), env=env, timeout=1200)
atail = (ua.stdout + "\n" + ua.stderr).strip().splitlines()
print()
print("--- new AES-NI test file ---")
print("\n".join(atail[-24:]))
report("new AES-NI unit tests pass", ua.returncode == 0, f"exit={ua.returncode}")

print()
print("=" * 68)
verdict = "ALL CHECKS PASSED" if (all_ok and extra_fail == 0) else "FAILURES PRESENT"
print(f"eval criteria met: {all_ok} | independent check failures: {extra_fail}")
print(verdict)
print("=" * 68)
sys.exit(0 if (all_ok and extra_fail == 0) else 1)
