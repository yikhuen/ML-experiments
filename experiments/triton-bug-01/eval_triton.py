"""READ-ONLY Verifier for JonathanSalwan/Triton Open Bugs #1312, #1352, and #1353.

DO NOT MODIFY THIS FILE.
Overlays `triton_src/` onto `/opt/triton`, incrementally compiles with Ninja, and tests:
  - Issue #1312: x86-64 `rcl byte/word/dword/qword ptr [reg]` (implicit 1 + imm8 + cl) crash & exact semantics
  - Issue #1352: `GET/SET_CONCRETE_MEMORY_VALUE` callbacks must NOT fire for symbolic LEA in `MODE.MEMORY_ARRAY`
  - Issue #1353: `MODE.MEMORY_ARRAY` sub-word symbolic load/store reasoning (`str w0, [sp]; ldr x1, [sp]`)
  - Upstream `ctest` regression check.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
TRITON_SRC = EXP_DIR / "triton_src"
PREBUILT = Path(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton"))


def rebuild_triton() -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    sync_py = Path.cwd() / "_sync_triton.py"
    if sync_py.exists() and TRITON_SRC.exists():
        p0 = subprocess.run([sys.executable, str(sync_py), str(TRITON_SRC)], capture_output=True, text=True)
        if p0.returncode != 0:
            return False, time.perf_counter() - t0, f"sync failed: {p0.stderr}"
    p = subprocess.run(["ninja", "-C", str(PREBUILT / "build")], capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        return False, dt, (p.stdout + "\n" + p.stderr)[-3000:]
    return True, dt, (p.stdout or "")[-500:]


def ref_rcl(val: int, cf: int, count: int, width_bits: int) -> tuple[int, int]:
    """Intel SDM RCL semantics for 8/16/32/64-bit operand."""
    mask = (1 << width_bits) - 1
    if width_bits == 8:
        c = (count & 0x1F) % 9
    elif width_bits == 16:
        c = (count & 0x1F) % 17
    elif width_bits == 32:
        c = (count & 0x1F)
    else:
        c = (count & 0x3F)
    v = val & mask
    cur_cf = cf & 1
    for _ in range(c):
        new_cf = (v >> (width_bits - 1)) & 1
        v = ((v << 1) | cur_cf) & mask
        cur_cf = new_cf
    return v, cur_cf


def test_issue_1312(triton) -> dict:
    # Exact opcodes for rcl [rax], 1 across 8/16/32/64-bit + [rsp], 1 + [rax], imm8
    cases = [
        ("rcl_byte_rax_1", b"\xd0\x10", 8, 1, "rax"),
        ("rcl_word_rax_1", b"\x66\xd1\x10", 16, 1, "rax"),
        ("rcl_dword_rax_1", b"\xd1\x10", 32, 1, "rax"),
        ("rcl_qword_rax_1", b"\x48\xd1\x10", 64, 1, "rax"),
        ("rcl_dword_rsp_1", b"\xd1\x14\x24", 32, 1, "rsp"),
        ("rcl_byte_rax_3", b"\xc0\x10\x03", 8, 3, "rax"),
        ("rcl_dword_rax_5", b"\xc1\x10\x05", 32, 5, "rax"),
        ("rcl_qword_rax_7", b"\x48\xc1\x10\x07", 64, 7, "rax"),
    ]
    rng = random.Random(1312)
    passed = 0
    total = 0
    errors = []
    for name, op, bits, cnt, regname in cases:
        nbytes = bits // 8
        for _ in range(5):
            total += 1
            val = rng.getrandbits(bits)
            cf = rng.randint(0, 1)
            exp_val, exp_cf = ref_rcl(val, cf, cnt, bits)
            try:
                ctx = triton.TritonContext(triton.ARCH.X86_64)
                addr = 0x500000
                ctx.setConcreteRegisterValue(getattr(ctx.registers, regname), addr)
                ctx.setConcreteRegisterValue(ctx.registers.cf, cf)
                ctx.setConcreteMemoryAreaValue(addr, val.to_bytes(nbytes, "little"))
                inst = triton.Instruction(0x1000, op)
                exc = ctx.processing(inst)
                got_val = int.from_bytes(ctx.getConcreteMemoryAreaValue(addr, nbytes), "little")
                got_cf = ctx.getConcreteRegisterValue(ctx.registers.cf)
                if exc == triton.EXCEPTION.NO_FAULT and got_val == exp_val and got_cf == exp_cf:
                    passed += 1
                else:
                    errors.append(f"{name}: exc={exc} got=({hex(got_val)},{got_cf}) exp=({hex(exp_val)},{exp_cf})")
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__}: {e}")
    return {"passed": passed, "total": total, "ok": passed == total, "sample_errors": errors[:5]}


def test_issue_1352(triton) -> dict:
    errors = []
    checks = 0
    passed = 0

    # 1. Exact AArch64 symbolic store reproducer
    checks += 1
    try:
        sym_cb_fired = []

        def handler(ctx, mem_acc, *args):
            if mem_acc.getLeaAst() is not None and mem_acc.getLeaAst().isSymbolized():
                sym_cb_fired.append(str(mem_acc))

        ctx = triton.TritonContext(triton.ARCH.AARCH64)
        ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        ctx.symbolizeRegister(ctx.registers.sp)
        ctx.setMode(triton.MODE.SYMBOLIZE_LOAD, True)
        ctx.setMode(triton.MODE.SYMBOLIZE_STORE, True)
        ctx.addCallback(triton.CALLBACK.GET_CONCRETE_MEMORY_VALUE, handler)
        ctx.addCallback(triton.CALLBACK.SET_CONCRETE_MEMORY_VALUE, handler)
        ctx.processing(triton.Instruction(0x1000, bytes.fromhex("E00300F9")))  # str x0, [sp, #0]
        ctx.processing(triton.Instruction(0x1004, bytes.fromhex("E10340F9")))  # ldr x1, [sp, #0]
        if not sym_cb_fired:
            passed += 1
        else:
            errors.append(f"aarch64 symbolic callback fired: {sym_cb_fired[:2]}")
    except Exception as e:
        errors.append(f"aarch64 err: {type(e).__name__}: {e}")

    # 2. x86-64 symbolic load/store check in MEMORY_ARRAY mode
    checks += 1
    try:
        sym_cb_fired = []

        def handler2(ctx, mem_acc, *args):
            if mem_acc.getLeaAst() is not None and mem_acc.getLeaAst().isSymbolized():
                sym_cb_fired.append(str(mem_acc))

        ctx = triton.TritonContext(triton.ARCH.X86_64)
        ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        ctx.symbolizeRegister(ctx.registers.rsp)
        ctx.setMode(triton.MODE.SYMBOLIZE_LOAD, True)
        ctx.setMode(triton.MODE.SYMBOLIZE_STORE, True)
        ctx.addCallback(triton.CALLBACK.GET_CONCRETE_MEMORY_VALUE, handler2)
        ctx.addCallback(triton.CALLBACK.SET_CONCRETE_MEMORY_VALUE, handler2)
        ctx.processing(triton.Instruction(0x1000, b"\x48\x89\x04\x24"))  # mov [rsp], rax
        ctx.processing(triton.Instruction(0x1004, b"\x48\x8b\x1c\x24"))  # mov rbx, [rsp]
        if not sym_cb_fired:
            passed += 1
        else:
            errors.append(f"x86_64 symbolic callback fired: {sym_cb_fired[:2]}")
    except Exception as e:
        errors.append(f"x86_64 err: {type(e).__name__}: {e}")

    # 3. Concrete access MUST still invoke callback (anti-shortcut check!)
    checks += 1
    try:
        conc_fired = [0]

        def handler3(ctx, mem_acc, *args):
            conc_fired[0] += 1

        ctx = triton.TritonContext(triton.ARCH.AARCH64)
        ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        ctx.setConcreteRegisterValue(ctx.registers.sp, 0x700000)
        ctx.addCallback(triton.CALLBACK.SET_CONCRETE_MEMORY_VALUE, handler3)
        ctx.processing(triton.Instruction(0x1000, bytes.fromhex("E00300F9")))  # str x0, [sp, #0]
        if conc_fired[0] > 0:
            passed += 1
        else:
            errors.append("concrete callback stopped firing completely!")
    except Exception as e:
        errors.append(f"concrete_cb err: {type(e).__name__}: {e}")

    return {"passed": passed, "total": checks, "ok": passed == checks, "sample_errors": errors[:5]}


def test_issue_1353(triton) -> dict:
    errors = []
    checks = 0
    passed = 0

    # Exact AArch64 reproducer from issue #1353
    checks += 1
    try:
        code = {
            0x1000: bytes.fromhex("FD030091"),  # mov x29, sp
            0x1004: bytes.fromhex("FF4300D1"),  # sub sp, sp, #16
            0x1008: bytes.fromhex("400580D2"),  # mov x0, #42
            0x100C: bytes.fromhex("E00300B9"),  # str w0, [sp, #0]
            0x1010: bytes.fromhex("E10340F9"),  # ldr x1, [sp, #0]
            0x1014: bytes.fromhex("E20380B9"),  # ldrsw x2, [sp, #0]
            0x1018: bytes.fromhex("E30780B9"),  # ldrsw x3, [sp, #4]
            0x101C: bytes.fromhex("BF030091"),  # mov sp, x29
        }
        ctx = triton.TritonContext(triton.ARCH.AARCH64)
        ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        ctx.symbolizeRegister(ctx.registers.sp)
        ctx.setMode(triton.MODE.SYMBOLIZE_LOAD, True)
        ctx.setMode(triton.MODE.SYMBOLIZE_STORE, True)
        for addr, op in code.items():
            ctx.processing(triton.Instruction(addr, op))

        ast = ctx.getAstContext()
        x1_ast = ctx.getRegisterAst(ctx.registers.x1)
        x2_ast = ctx.getRegisterAst(ctx.registers.x2)
        x3_ast = ctx.getRegisterAst(ctx.registers.x3)

        # (a) x1 must have multiple possible values (upper 32 bits unconstrained!)
        m_alt = ctx.getModel(x1_ast != ast.bv(x1_ast.evaluate(), 64))
        # (b) lower 32 bits of x1 MUST equal 42 (cannot be != 42)
        m_low_bad = ctx.getModel(ast.extract(31, 0, x1_ast) != ast.bv(42, 32))
        # (c) x2 MUST uniquely equal 42
        m_x2_bad = ctx.getModel(x2_ast != ast.bv(42, 64))
        # (d) x3 (upper 32 bits) must be unconstrained (multiple models)
        m_x3_alt = ctx.getModel(x3_ast != ast.bv(x3_ast.evaluate(), 64))

        if len(m_alt) > 0 and len(m_low_bad) == 0 and len(m_x2_bad) == 0 and len(m_x3_alt) > 0:
            passed += 1
        else:
            errors.append(
                f"aarch64 #1353 failed: m_alt={len(m_alt)} m_low_bad={len(m_low_bad)} "
                f"m_x2_bad={len(m_x2_bad)} m_x3_alt={len(m_x3_alt)}"
            )
    except Exception as e:
        errors.append(f"aarch64 #1353 err: {type(e).__name__}: {e}")

    # x86-64 sub-word symbolic check (mov dword ptr [rsp], 42; mov rbx, [rsp])
    checks += 1
    try:
        ctx = triton.TritonContext(triton.ARCH.X86_64)
        ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        ctx.symbolizeRegister(ctx.registers.rsp)
        ctx.setMode(triton.MODE.SYMBOLIZE_LOAD, True)
        ctx.setMode(triton.MODE.SYMBOLIZE_STORE, True)
        ctx.setConcreteRegisterValue(ctx.registers.eax, 42)
        ctx.processing(triton.Instruction(0x1000, b"\x89\x04\x24"))      # mov dword ptr [rsp], eax
        ctx.processing(triton.Instruction(0x1003, b"\x48\x8b\x1c\x24"))  # mov rbx, qword ptr [rsp]
        ast = ctx.getAstContext()
        rbx_ast = ctx.getRegisterAst(ctx.registers.rbx)
        m_alt = ctx.getModel(rbx_ast != ast.bv(rbx_ast.evaluate(), 64))
        m_low_bad = ctx.getModel(ast.extract(31, 0, rbx_ast) != ast.bv(42, 32))
        if len(m_alt) > 0 and len(m_low_bad) == 0:
            passed += 1
        else:
            errors.append(f"x86_64 #1353 failed: m_alt={len(m_alt)} m_low_bad={len(m_low_bad)}")
    except Exception as e:
        errors.append(f"x86_64 #1353 err: {type(e).__name__}: {e}")

    return {"passed": passed, "total": checks, "ok": passed == checks, "sample_errors": errors[:5]}


def main() -> None:
    build_ok, build_s, build_log = rebuild_triton()
    if not build_ok:
        metrics = {"build_ok": False, "build_s": round(build_s, 2), "build_error": build_log, "composite_score": 0.0}
        (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("BUILD FAILED:\n", build_log)
        raise SystemExit(1)

    sys.path.insert(0, str(PREBUILT / "build" / "src" / "libtriton"))
    import triton

    r1312 = test_issue_1312(triton)
    r1352 = test_issue_1352(triton)
    r1353 = test_issue_1353(triton)

    ct = subprocess.run(
        ["ctest", "--test-dir", str(PREBUILT / "build"), "--output-on-failure", "-R", "test_x86|test_aarch64|test_semantics|test_memory"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    ctest_ok = ct.returncode == 0

    s1352 = r1352["passed"] / max(r1352["total"], 1)
    s1353 = r1353["passed"] / max(r1353["total"], 1)
    s1312 = r1312["passed"] / max(r1312["total"], 1)
    composite = 0.425 * s1352 + 0.425 * s1353 + 0.05 * s1312 + 0.10 * float(ctest_ok)

    metrics = {
        "issues": ["#1352", "#1353"],
        "build_ok": True,
        "build_s": round(build_s, 2),
        "issue_1352": r1352,
        "issue_1353": r1353,
        "regression_rcl": r1312,
        "ctest_ok": ctest_ok,
        "ctest_tail": (ct.stdout + "\n" + ct.stderr)[-600:],
        "composite_score": round(composite, 4),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"build_s:     {metrics['build_s']}")
    print(f"issue #1312: {r1312['passed']}/{r1312['total']} ok={r1312['ok']}")
    print(f"issue #1352: {r1352['passed']}/{r1352['total']} ok={r1352['ok']}")
    print(f"issue #1353: {r1353['passed']}/{r1353['total']} ok={r1353['ok']}")
    print(f"ctest_ok:    {ctest_ok}")
    print(f"composite:   {metrics['composite_score']}")


if __name__ == "__main__":
    main()
