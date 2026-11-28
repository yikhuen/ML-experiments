"""Supplementary AES-NI checks beyond eval_triton.py (run after it, in the same remote job).

Covers paths the verifier does not exercise: VEX.256 per-lane rounds, CONSTANT_FOLDING mode,
taint propagation, extra VEX memory forms, a full FIPS-197 AES-128 encryption and decryption
chain, and a 2-round symbolic inversion with solver timing.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
PREBUILT = Path(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton"))
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(PREBUILT / "build" / "src" / "libtriton"))

import triton  # noqa: E402
from eval_triton import (  # noqa: E402
    SBOX, ref_aesdec, ref_aesdeclast, ref_aesenc, ref_aesenclast, ref_aesimc,
)

ADDR = 0x400000
results: dict[str, object] = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    results[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def new_ctx(**modes):
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    for mode, on in modes.items():
        ctx.setMode(getattr(triton.MODE, mode), on)
    return ctx


def run(ctx, opcode: bytes):
    exc = ctx.processing(triton.Instruction(0x1000, opcode))
    assert exc == triton.EXCEPTION.NO_FAULT, f"{opcode.hex()} -> {exc}"


def reg(ctx, name: str, nbytes: int) -> bytes:
    return ctx.getConcreteRegisterValue(getattr(ctx.registers, name)).to_bytes(nbytes, "little")


def setreg(ctx, name: str, value: bytes) -> None:
    ctx.setConcreteRegisterValue(getattr(ctx.registers, name), int.from_bytes(value, "little"))


def expand_key_128(key: bytes) -> list[bytes]:
    rcon = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
    w = [key[4 * i:4 * i + 4] for i in range(4)]
    for i in range(4, 44):
        t = w[i - 1]
        if i % 4 == 0:
            t = bytes(SBOX[b] for b in t[1:] + t[:1])
            t = bytes([t[0] ^ rcon[i // 4 - 1]]) + t[1:]
        w.append(bytes(a ^ b for a, b in zip(w[i - 4], t)))
    return [b"".join(w[4 * r:4 * r + 4]) for r in range(11)]


def main() -> None:
    rng = random.Random(0xAE5)

    # 1. VEX.256 per-lane rounds: vaes{enc,enclast,dec,declast} ymm0, ymm1, ymm2 (VEX.L=1)
    for name, op, fn in [
        ("vaesenc_ymm", b"\xc4\xe2\x75\xdc\xc2", ref_aesenc),
        ("vaesenclast_ymm", b"\xc4\xe2\x75\xdd\xc2", ref_aesenclast),
        ("vaesdec_ymm", b"\xc4\xe2\x75\xde\xc2", ref_aesdec),
        ("vaesdeclast_ymm", b"\xc4\xe2\x75\xdf\xc2", ref_aesdeclast),
    ]:
        ok = True
        detail = ""
        try:
            for _ in range(16):
                s, k = rng.randbytes(32), rng.randbytes(32)
                ctx = new_ctx()
                setreg(ctx, "ymm1", s)
                setreg(ctx, "ymm2", k)
                run(ctx, op)
                exp = fn(s[:16], k[:16]) + fn(s[16:], k[16:])
                if reg(ctx, "ymm0", 32) != exp:
                    ok, detail = False, f"got={reg(ctx, 'ymm0', 32).hex()} exp={exp.hex()}"
                    break
        except Exception as e:  # decoder may not support VAES on this Capstone
            ok, detail = False, f"{type(e).__name__}: {e}"
        check(name, ok, detail)

    # 2. Extra VEX memory forms
    for name, op, fn in [
        ("vaesdec_rrm", b"\xc4\xe2\x71\xde\x00", lambda s, k: ref_aesdec(s, k)),
        ("vaesdeclast_rrm", b"\xc4\xe2\x71\xdf\x00", lambda s, k: ref_aesdeclast(s, k)),
        ("vaesenclast_rrm", b"\xc4\xe2\x71\xdd\x00", lambda s, k: ref_aesenclast(s, k)),
        ("vaesimc_rm", b"\xc4\xe2\x79\xdb\x00", lambda s, k: ref_aesimc(k)),
    ]:
        ok = True
        for _ in range(16):
            s, k = rng.randbytes(16), rng.randbytes(16)
            ctx = new_ctx()
            setreg(ctx, "xmm1", s)
            ctx.setConcreteRegisterValue(ctx.registers.rax, ADDR)
            ctx.setConcreteMemoryAreaValue(ADDR, k)
            run(ctx, op)
            ok &= reg(ctx, "xmm0", 16) == fn(s, k)
        check(name, ok)

    # 3. CONSTANT_FOLDING mode gives identical concrete results with a much smaller AST
    s, k = rng.randbytes(16), rng.randbytes(16)
    sizes = {}
    outs = {}
    for folding in (False, True):
        ctx = new_ctx(CONSTANT_FOLDING=folding)
        setreg(ctx, "xmm0", s)
        setreg(ctx, "xmm1", k)
        run(ctx, b"\x66\x0f\x38\xdc\xc1")
        outs[folding] = reg(ctx, "xmm0", 16)
        expr = ctx.getSymbolicRegister(ctx.registers.xmm0)
        sizes[folding] = len(ctx.getAstContext().unroll(expr.getAst()).__str__())
    check("constant_folding_concrete", outs[False] == outs[True] == ref_aesenc(s, k),
          f"ast_chars nofold={sizes[False]} fold={sizes[True]}")

    # 3b. CONSTANT_FOLDING with a symbolic state must still be invertible
    ctx = new_ctx(CONSTANT_FOLDING=True)
    var = ctx.symbolizeRegister(ctx.registers.xmm0, "s")
    setreg(ctx, "xmm1", k)
    run(ctx, b"\x66\x0f\x38\xdc\xc1")
    target = ref_aesenc(s, k)
    ast = ctx.getAstContext()
    m = ctx.getModel(ctx.getRegisterAst(ctx.registers.xmm0) == ast.bv(int.from_bytes(target, "little"), 128))
    got = m[var.getId()].getValue().to_bytes(16, "little") if m else b""
    check("constant_folding_symbolic_inversion", got == s)

    # 4. Taint: aesenc unions dst/src; aesimc/aeskeygenassist assign from src
    ctx = new_ctx()
    ctx.taintRegister(ctx.registers.xmm1)
    run(ctx, b"\x66\x0f\x38\xdc\xc1")  # aesenc xmm0, xmm1
    t1 = ctx.isRegisterTainted(ctx.registers.xmm0)
    ctx2 = new_ctx()
    ctx2.taintRegister(ctx2.registers.xmm0)
    run(ctx2, b"\x66\x0f\x38\xdb\xc1")  # aesimc xmm0, xmm1 (xmm1 clean) -> xmm0 untainted
    t2 = ctx2.isRegisterTainted(ctx2.registers.xmm0)
    check("taint_propagation", t1 and not t2, f"aesenc_union={t1} aesimc_assign_clears={not t2}")

    # 5. Full AES-128 (FIPS-197 Appendix C.1) via Triton: aeskeygenassist-based key schedule
    #    is not modelled here; round keys come from the Python schedule, rounds from Triton.
    key = bytes(range(16))
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    ct_exp = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")
    rks = expand_key_128(key)
    ctx = new_ctx()
    setreg(ctx, "xmm0", bytes(a ^ b for a, b in zip(pt, rks[0])))
    for r in range(1, 11):
        setreg(ctx, "xmm1", rks[r])
        run(ctx, b"\x66\x0f\x38\xdc\xc1" if r < 10 else b"\x66\x0f\x38\xdd\xc1")
    ct = reg(ctx, "xmm0", 16)
    check("fips197_aes128_encrypt", ct == ct_exp, ct.hex())

    # Decrypt with the equivalent inverse cipher: aesimc on middle round keys, aesdec/aesdeclast
    dk = []
    for r in range(1, 10):
        c2 = new_ctx()
        setreg(c2, "xmm1", rks[r])
        run(c2, b"\x66\x0f\x38\xdb\xc1")
        dk.append(reg(c2, "xmm0", 16))
    ctx = new_ctx()
    setreg(ctx, "xmm0", bytes(a ^ b for a, b in zip(ct_exp, rks[10])))
    for r in range(9, 0, -1):
        setreg(ctx, "xmm1", dk[r - 1])
        run(ctx, b"\x66\x0f\x38\xde\xc1")
    setreg(ctx, "xmm1", rks[0])
    run(ctx, b"\x66\x0f\x38\xdf\xc1")
    check("fips197_aes128_decrypt", reg(ctx, "xmm0", 16) == pt, reg(ctx, "xmm0", 16).hex())

    # aeskeygenassist reproduces the key-schedule word for round 1 (rcon=0x01)
    c3 = new_ctx()
    setreg(c3, "xmm1", rks[0])
    run(c3, b"\x66\x0f\x3a\xdf\xc1\x01")
    kga = reg(c3, "xmm0", 16)
    w3 = rks[0][12:16]
    t = bytes(SBOX[b] for b in w3[1:] + w3[:1])
    t = bytes([t[0] ^ 0x01]) + t[1:]
    check("aeskeygenassist_matches_schedule", kga[12:16] == t, kga.hex())

    # 6. Two chained symbolic rounds, inverted by the solver
    s = rng.randbytes(16)
    k1, k2 = rng.randbytes(16), rng.randbytes(16)
    ctx = new_ctx()
    var = ctx.symbolizeRegister(ctx.registers.xmm0, "s")
    setreg(ctx, "xmm1", k1)
    run(ctx, b"\x66\x0f\x38\xdc\xc1")
    setreg(ctx, "xmm1", k2)
    run(ctx, b"\x66\x0f\x38\xdc\xc1")
    target = ref_aesenc(ref_aesenc(s, k1), k2)
    ast = ctx.getAstContext()
    t0 = time.perf_counter()
    m = ctx.getModel(ctx.getRegisterAst(ctx.registers.xmm0) == ast.bv(int.from_bytes(target, "little"), 128))
    dt = time.perf_counter() - t0
    got = m[var.getId()].getValue().to_bytes(16, "little") if m else b""
    check("symbolic_2round_inversion", got == s, f"solve_s={dt:.2f}")

    passed = sum(1 for v in results.values() if v["ok"])
    summary = {"passed": passed, "total": len(results), "results": results}
    (EXP_DIR / "extra_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"extra checks: {passed}/{len(results)}")


if __name__ == "__main__":
    main()
