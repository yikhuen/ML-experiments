"""READ-ONLY Verifier for JonathanSalwan/Triton Issue #1503 (x86-64 AES-NI + VEX semantics).

DO NOT MODIFY THIS FILE.
Overlays `triton_src/` onto `/opt/triton`, incrementally compiles with Ninja, and validates:
  1. Concrete semantics for AESENC, AESENCLAST, AESDEC, AESDECLAST, AESIMC, AESKEYGENASSIST
     (register-register AND memory operand forms) + VEX VAES* forms across FIPS-197 & 64 random vectors.
  2. Full symbolic SMT inversion via Z3 (`ctx.symbolizeRegister(xmm0)` -> `aesenc` -> `ctx.getModel(...)`).
  3. Existing upstream Triton `ctest` regression test suite.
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

# Pure-Python FIPS-197 AES-NI reference oracle (XMM little-endian byte order: byte[0] = bits 7:0)
SBOX = bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d8311504c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f8453d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa851a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d197360814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df8ca1890dbfe6426841992d0fb054bb16"
)
INV_SBOX = bytes(SBOX.index(i) for i in range(256))


def _gf_mul(a: int, b: int) -> int:
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


def _shift_rows(s: bytes) -> bytes:
    out = bytearray(16)
    for r in range(4):
        for c in range(4):
            out[r + 4 * c] = s[r + 4 * ((c + r) % 4)]
    return bytes(out)


def _inv_shift_rows(s: bytes) -> bytes:
    out = bytearray(16)
    for r in range(4):
        for c in range(4):
            out[r + 4 * c] = s[r + 4 * ((c - r) % 4)]
    return bytes(out)


def _mix_columns(s: bytes) -> bytes:
    out = bytearray(16)
    for c in range(4):
        a0, a1, a2, a3 = s[4 * c : 4 * c + 4]
        out[4 * c + 0] = _gf_mul(a0, 2) ^ _gf_mul(a1, 3) ^ a2 ^ a3
        out[4 * c + 1] = a0 ^ _gf_mul(a1, 2) ^ _gf_mul(a2, 3) ^ a3
        out[4 * c + 2] = a0 ^ a1 ^ _gf_mul(a2, 2) ^ _gf_mul(a3, 3)
        out[4 * c + 3] = _gf_mul(a0, 3) ^ a1 ^ a2 ^ _gf_mul(a3, 2)
    return bytes(out)


def _inv_mix_columns(s: bytes) -> bytes:
    out = bytearray(16)
    for c in range(4):
        a0, a1, a2, a3 = s[4 * c : 4 * c + 4]
        out[4 * c + 0] = _gf_mul(a0, 14) ^ _gf_mul(a1, 11) ^ _gf_mul(a2, 13) ^ _gf_mul(a3, 9)
        out[4 * c + 1] = _gf_mul(a0, 9) ^ _gf_mul(a1, 14) ^ _gf_mul(a2, 11) ^ _gf_mul(a3, 13)
        out[4 * c + 2] = _gf_mul(a0, 13) ^ _gf_mul(a1, 9) ^ _gf_mul(a2, 14) ^ _gf_mul(a3, 11)
        out[4 * c + 3] = _gf_mul(a0, 11) ^ _gf_mul(a1, 13) ^ _gf_mul(a2, 9) ^ _gf_mul(a3, 14)
    return bytes(out)


def ref_aesenc(s: bytes, k: bytes) -> bytes:
    t = _mix_columns(bytes(SBOX[b] for b in _shift_rows(s)))
    return bytes(x ^ y for x, y in zip(t, k))


def ref_aesenclast(s: bytes, k: bytes) -> bytes:
    t = bytes(SBOX[b] for b in _shift_rows(s))
    return bytes(x ^ y for x, y in zip(t, k))


def ref_aesdec(s: bytes, k: bytes) -> bytes:
    t = _inv_mix_columns(bytes(INV_SBOX[b] for b in _inv_shift_rows(s)))
    return bytes(x ^ y for x, y in zip(t, k))


def ref_aesdeclast(s: bytes, k: bytes) -> bytes:
    t = bytes(INV_SBOX[b] for b in _inv_shift_rows(s))
    return bytes(x ^ y for x, y in zip(t, k))


def ref_aesimc(s: bytes) -> bytes:
    return _inv_mix_columns(s)


def ref_aeskeygenassist(src: bytes, rcon: int) -> bytes:
    def subword(w: bytes) -> int:
        return int.from_bytes(bytes(SBOX[b] for b in w), "little")

    def rotword_sub(w: bytes) -> int:
        sw = bytes(SBOX[b] for b in w)
        return int.from_bytes(sw[1:] + sw[:1], "little")

    x1 = src[4:8]
    x3 = src[12:16]
    w0 = subword(x1)
    w1 = rotword_sub(x1) ^ (rcon & 0xFF)
    w2 = subword(x3)
    w3 = rotword_sub(x3) ^ (rcon & 0xFF)
    return b"".join(w.to_bytes(4, "little") for w in (w0, w1, w2, w3))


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


def _run_x86_op(opcode: bytes, xmm0: bytes, xmm1: bytes, mem: bytes | None = None):
    import triton

    ctx = triton.TritonContext(triton.ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, int.from_bytes(xmm0, "little"))
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(xmm1, "little"))
    if mem is not None:
        addr = 0x400000
        ctx.setConcreteRegisterValue(ctx.registers.rax, addr)
        ctx.setConcreteMemoryAreaValue(addr, mem)
    inst = triton.Instruction(0x1000, opcode)
    exc = ctx.processing(inst)
    out = ctx.getConcreteRegisterValue(ctx.registers.xmm0).to_bytes(16, "little")
    return exc == triton.EXCEPTION.NO_FAULT, out, str(exc)


def _run_vex_op(opcode: bytes, xmm1: bytes, xmm2: bytes, mem: bytes | None = None):
    import triton

    ctx = triton.TritonContext(triton.ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, 0)
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(xmm1, "little"))
    ctx.setConcreteRegisterValue(ctx.registers.xmm2, int.from_bytes(xmm2, "little"))
    if mem is not None:
        addr = 0x400000
        ctx.setConcreteRegisterValue(ctx.registers.rax, addr)
        ctx.setConcreteMemoryAreaValue(addr, mem)
    inst = triton.Instruction(0x1000, opcode)
    exc = ctx.processing(inst)
    out = ctx.getConcreteRegisterValue(ctx.registers.xmm0).to_bytes(16, "little")
    return exc == triton.EXCEPTION.NO_FAULT, out, str(exc)


def main() -> None:
    build_ok, build_s, build_log = rebuild_triton()
    if not build_ok:
        metrics = {"build_ok": False, "build_s": round(build_s, 2), "build_error": build_log, "composite_score": 0.0}
        (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("BUILD FAILED:\n", build_log)
        raise SystemExit(1)

    sys.path.insert(0, str(PREBUILT / "build" / "src" / "libtriton"))
    import triton

    rng = random.Random(1503)
    N = 64
    pairs = [(rng.randbytes(16), rng.randbytes(16)) for _ in range(N)]
    # Add FIPS-197 canonical round-1 vector as pair 0
    pairs[0] = (
        bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808"),
        bytes.fromhex("a0fafe1788542cb123a339392a6c7605"),
    )

    sse_specs = [
        ("aesenc_rr", b"\x66\x0f\x38\xdc\xc1", lambda s, k: ref_aesenc(s, k), False),
        ("aesenc_rm", b"\x66\x0f\x38\xdc\x00", lambda s, k: ref_aesenc(s, k), True),
        ("aesenclast_rr", b"\x66\x0f\x38\xdd\xc1", lambda s, k: ref_aesenclast(s, k), False),
        ("aesenclast_rm", b"\x66\x0f\x38\xdd\x00", lambda s, k: ref_aesenclast(s, k), True),
        ("aesdec_rr", b"\x66\x0f\x38\xde\xc1", lambda s, k: ref_aesdec(s, k), False),
        ("aesdec_rm", b"\x66\x0f\x38\xde\x00", lambda s, k: ref_aesdec(s, k), True),
        ("aesdeclast_rr", b"\x66\x0f\x38\xdf\xc1", lambda s, k: ref_aesdeclast(s, k), False),
        ("aesdeclast_rm", b"\x66\x0f\x38\xdf\x00", lambda s, k: ref_aesdeclast(s, k), True),
        ("aesimc_rr", b"\x66\x0f\x38\xdb\xc1", lambda s, k: ref_aesimc(k), False),
        ("aesimc_rm", b"\x66\x0f\x38\xdb\x00", lambda s, k: ref_aesimc(k), True),
        ("aeskeygenassist_rr_01", b"\x66\x0f\x3a\xdf\xc1\x01", lambda s, k: ref_aeskeygenassist(k, 0x01), False),
        ("aeskeygenassist_rm_1b", b"\x66\x0f\x3a\xdf\x00\x1b", lambda s, k: ref_aeskeygenassist(k, 0x1B), True),
    ]

    # VEX.128.66.0F38.WIG: C4 E2 71 DC C2 -> vaesenc xmm0, xmm1, xmm2
    vex_specs = [
        ("vaesenc_rrr", b"\xc4\xe2\x71\xdc\xc2", lambda s, k: ref_aesenc(s, k), False),
        ("vaesenc_rrm", b"\xc4\xe2\x71\xdc\x00", lambda s, k: ref_aesenc(s, k), True),
        ("vaesenclast_rrr", b"\xc4\xe2\x71\xdd\xc2", lambda s, k: ref_aesenclast(s, k), False),
        ("vaesdec_rrr", b"\xc4\xe2\x71\xde\xc2", lambda s, k: ref_aesdec(s, k), False),
        ("vaesdeclast_rrr", b"\xc4\xe2\x71\xdf\xc2", lambda s, k: ref_aesdeclast(s, k), False),
        ("vaesimc_rr", b"\xc4\xe2\x79\xdb\xc1", lambda s, k: ref_aesimc(s), False),
        ("vaeskeygenassist_rr_02", b"\xc4\xe3\x79\xdf\xc1\x02", lambda s, k: ref_aeskeygenassist(s, 0x02), False),
    ]

    sse_results = {}
    for name, op, fn, use_mem in sse_specs:
        passed = 0
        last_err = ""
        for s, k in pairs:
            ok, got, err = _run_x86_op(op, s, k, mem=k if use_mem else None)
            exp = fn(s, k)
            if ok and got == exp:
                passed += 1
            else:
                last_err = err if not ok else f"mismatch got={got.hex()} exp={exp.hex()}"
        sse_results[name] = {"passed": passed, "total": N, "ok": passed == N, "last_err": last_err}

    vex_results = {}
    for name, op, fn, use_mem in vex_specs:
        passed = 0
        last_err = ""
        for s, k in pairs:
            ok, got, err = _run_vex_op(op, s, k, mem=k if use_mem else None)
            exp = fn(s, k)
            if ok and got == exp:
                passed += 1
            else:
                last_err = err if not ok else f"mismatch got={got.hex()} exp={exp.hex()}"
        vex_results[name] = {"passed": passed, "total": N, "ok": passed == N, "last_err": last_err}

    # Symbolic SMT inversion test on aesenc xmm0, xmm1
    sym_ok = False
    sym_detail = ""
    try:
        secret_state = bytes.fromhex("00112233445566778899aabbccddeeff")
        round_key = bytes.fromhex("0f1e2d3c4b5a69788796a5b4c3d2e1f0")
        expected_out = ref_aesenc(secret_state, round_key)

        ctx = triton.TritonContext(triton.ARCH.X86_64)
        sym_var = ctx.symbolizeRegister(ctx.registers.xmm0, "state")
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(round_key, "little"))
        inst = triton.Instruction(0x1000, b"\x66\x0f\x38\xdc\xc1")  # aesenc xmm0, xmm1
        exc = ctx.processing(inst)
        out_ast = ctx.getRegisterAst(ctx.registers.xmm0)
        if exc == triton.EXCEPTION.NO_FAULT and out_ast.isSymbolized():
            astCtxt = ctx.getAstContext()
            model = ctx.getModel(out_ast == astCtxt.bv(int.from_bytes(expected_out, "little"), 128))
            if model and sym_var.getId() in model:
                recovered = model[sym_var.getId()].getValue().to_bytes(16, "little")
                sym_ok = recovered == secret_state
                sym_detail = f"recovered={recovered.hex()} match={sym_ok}"
            else:
                sym_detail = f"empty_or_missing_model (keys={list(model.keys()) if model else []})"
        else:
            sym_detail = f"exc={exc} isSymbolized={out_ast.isSymbolized()}"
    except Exception as e:
        sym_detail = f"exception: {type(e).__name__}: {e}"

    # Existing ctest x86 regression check
    ct = subprocess.run(
        ["ctest", "--test-dir", str(PREBUILT / "build"), "--output-on-failure", "-R", "test_x86|test_semantics|test_ast"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    ctest_ok = ct.returncode == 0

    sse_rate = sum(v["passed"] for v in sse_results.values()) / (len(sse_results) * N)
    vex_rate = sum(v["passed"] for v in vex_results.values()) / (len(vex_results) * N)
    composite = 0.45 * sse_rate + 0.25 * vex_rate + 0.20 * float(sym_ok) + 0.10 * float(ctest_ok)

    metrics = {
        "issue": "JonathanSalwan/Triton#1503",
        "build_ok": True,
        "build_s": round(build_s, 2),
        "sse_pass_rate": round(sse_rate, 4),
        "vex_pass_rate": round(vex_rate, 4),
        "symbolic_smt_inversion_ok": sym_ok,
        "symbolic_detail": sym_detail,
        "ctest_ok": ctest_ok,
        "ctest_tail": (ct.stdout + "\n" + ct.stderr)[-600:],
        "composite_score": round(composite, 4),
        "sse_results": sse_results,
        "vex_results": vex_results,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"build_s:       {metrics['build_s']}")
    print(f"sse_pass_rate: {metrics['sse_pass_rate']} | vex_pass_rate: {metrics['vex_pass_rate']}")
    print(f"symbolic_smt:  {sym_ok} ({sym_detail})")
    print(f"ctest_ok:      {ctest_ok}")
    print(f"composite:     {metrics['composite_score']}")


if __name__ == "__main__":
    main()
