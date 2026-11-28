"""Extra end-to-end checks for the local AES-NI semantics (Triton issue #1503).

Run after eval_triton.py has rebuilt Triton:
  python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-aes-01/eval_triton.py >/dev/null && python experiments/triton-aes-01/test_aes_extra.py"

Checks:
  1. Full AES-128 encryption of the FIPS-197 Appendix C.1 vector: key schedule built with
     AESKEYGENASSIST + shuffles, then 9x AESENC + AESENCLAST.
  2. Decryption back to plaintext via AESIMC'd round keys, AESDEC x9 + AESDECLAST.
  3. VEX.128 forms zero bits 255:128 of the destination YMM register (legacy SSE: parity with upstream PXOR).
  4. Symbolic inversion through AESDEC and AESIMC with Z3.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton")) / "build" / "src" / "libtriton"))
import triton  # noqa: E402

# Hand-encoded opcodes (no assembler dependency). ModRM for reg-reg: 0xC0 | reg << 3 | rm.
ASM = {
    "aeskeygenassist xmm2, xmm1, imm": bytes.fromhex("660f3adfd1"),  # + imm8
    "pshufd xmm2, xmm2, 0xff": bytes.fromhex("660f70d2ff"),
    "movdqa xmm3, xmm1": bytes.fromhex("660f6fd9"),
    "pslldq xmm3, 4": bytes.fromhex("660f73fb04"),
    "pxor xmm1, xmm3": bytes.fromhex("660fefcb"),
    "pxor xmm1, xmm2": bytes.fromhex("660fefca"),
    "aesenc xmm0, xmm4": bytes.fromhex("660f38dcc4"),
    "aesenclast xmm0, xmm4": bytes.fromhex("660f38ddc4"),
    "aesimc xmm4, xmm5": bytes.fromhex("660f38dbe5"),
    "aesdec xmm0, xmm4": bytes.fromhex("660f38dec4"),
    "aesdeclast xmm0, xmm4": bytes.fromhex("660f38dfc4"),
    "aesenc xmm0, xmm1": bytes.fromhex("660f38dcc1"),
    "aesenclast xmm0, xmm1": bytes.fromhex("660f38ddc1"),
    "aesdec xmm0, xmm1": bytes.fromhex("660f38dec1"),
    "aesimc xmm0, xmm0": bytes.fromhex("660f38dbc0"),
    "aesimc xmm0, xmm1": bytes.fromhex("660f38dbc1"),
    "vaesenc xmm0, xmm1, xmm2": bytes.fromhex("c4e271dcc2"),
    "pxor xmm0, xmm1": bytes.fromhex("660fefc1"),
}

KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
PT = bytes.fromhex("00112233445566778899aabbccddeeff")
CT = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def to_int(b: bytes) -> int:
    return int.from_bytes(b, "little")


def to_bytes(v: int) -> bytes:
    return v.to_bytes(16, "little")


class Emu:
    def __init__(self) -> None:
        self.ctx = triton.TritonContext(triton.ARCH.X86_64)
        self.pc = 0x1000

    def run(self, opcode: bytes) -> None:
        inst = triton.Instruction(self.pc, opcode)
        exc = self.ctx.processing(inst)
        if exc != triton.EXCEPTION.NO_FAULT:
            raise RuntimeError(f"fault {exc} on {inst}")
        self.pc += len(opcode)

    def reg(self, name: str):
        return getattr(self.ctx.registers, name)

    def get(self, name: str) -> int:
        return self.ctx.getConcreteRegisterValue(self.reg(name))

    def set(self, name: str, v: int) -> None:
        # Drop any symbolic expression first, otherwise later partial writes rebuild the
        # register from the stale AST instead of this concrete value.
        self.ctx.concretizeRegister(self.reg(name))
        self.ctx.setConcreteRegisterValue(self.reg(name), v)


def expand_key(emu: Emu) -> list[int]:
    """Classic AES-128 key expansion using AESKEYGENASSIST (Intel white paper sequence)."""
    emu.set("xmm1", to_int(KEY))
    keys = [emu.get("xmm1")]
    for rcon in RCON:
        emu.run(ASM["aeskeygenassist xmm2, xmm1, imm"] + bytes([rcon]))
        emu.run(ASM["pshufd xmm2, xmm2, 0xff"])
        # xmm1 ^= xmm1 << 32 (three times), then xmm1 ^= xmm2
        for _ in range(3):
            emu.run(ASM["movdqa xmm3, xmm1"])
            emu.run(ASM["pslldq xmm3, 4"])
            emu.run(ASM["pxor xmm1, xmm3"])
        emu.run(ASM["pxor xmm1, xmm2"])
        keys.append(emu.get("xmm1"))
    return keys


def test_encrypt_decrypt() -> None:
    emu = Emu()
    keys = expand_key(emu)
    check("key_schedule_last_round_key", to_bytes(keys[10]) == bytes.fromhex("13111d7fe3944a17f307a78b4d2b30c5"),
          to_bytes(keys[10]).hex())

    emu.set("xmm0", to_int(PT) ^ keys[0])
    for r in range(1, 10):
        emu.set("xmm4", keys[r])
        emu.run(ASM["aesenc xmm0, xmm4"])
    emu.set("xmm4", keys[10])
    emu.run(ASM["aesenclast xmm0, xmm4"])
    got = to_bytes(emu.get("xmm0"))
    check("fips197_c1_encrypt", got == CT, got.hex())

    # Equivalent inverse cipher: decryption keys are AESIMC(k[9..1])
    emu.set("xmm0", to_int(CT) ^ keys[10])
    for r in range(9, 0, -1):
        emu.set("xmm5", keys[r])
        emu.run(ASM["aesimc xmm4, xmm5"])
        emu.run(ASM["aesdec xmm0, xmm4"])
    emu.set("xmm4", keys[0])
    emu.run(ASM["aesdeclast xmm0, xmm4"])
    got = to_bytes(emu.get("xmm0"))
    check("fips197_c1_decrypt", got == PT, got.hex())


def test_vex_upper_zeroing() -> None:
    emu = Emu()
    emu.set("ymm0", (1 << 256) - 1)
    emu.set("xmm1", to_int(PT))
    emu.set("xmm2", to_int(KEY))
    emu.run(ASM["vaesenc xmm0, xmm1, xmm2"])
    ymm0 = emu.get("ymm0")
    check("vex_upper_ymm_zeroed", (ymm0 >> 128) == 0, hex(ymm0 >> 128))

    # Legacy SSE should architecturally preserve bits 255:128, but Triton's symbolic engine
    # zero-extends every XMM write into the ZMM parent (insertSubRegisterInParent, zxForAssign=true),
    # so upstream SSE ops such as PXOR clear them too. Only require parity with upstream PXOR here.
    def upper_after(op: bytes) -> int:
        e = Emu()
        e.set("ymm0", (1 << 256) - 1)
        e.set("xmm1", to_int(KEY))
        e.run(op)
        return e.get("ymm0") >> 128

    aes_hi, pxor_hi = upper_after(ASM["aesenc xmm0, xmm1"]), upper_after(ASM["pxor xmm0, xmm1"])
    check("sse_upper_matches_upstream_pxor", aes_hi == pxor_hi, f"aesenc={aes_hi:#x} pxor={pxor_hi:#x}")


def symbolic_invert(opcode: bytes, secret: bytes, other: bytes | None) -> tuple[bool, str]:
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    # Concrete pass to compute the expected output
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, to_int(secret))
    if other is not None:
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, to_int(other))
    ctx.processing(triton.Instruction(0x1000, opcode))
    expected = ctx.getConcreteRegisterValue(ctx.registers.xmm0)

    ctx = triton.TritonContext(triton.ARCH.X86_64)
    var = ctx.symbolizeRegister(ctx.registers.xmm0, "state")
    if other is not None:
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, to_int(other))
    ctx.processing(triton.Instruction(0x1000, opcode))
    ast = ctx.getAstContext()
    model = ctx.getModel(ctx.getRegisterAst(ctx.registers.xmm0) == ast.bv(expected, 128))
    if var.getId() not in model:
        return False, "no model"
    rec = to_bytes(model[var.getId()].getValue())
    return rec == secret, rec.hex()


def test_symbolic() -> None:
    secret = bytes.fromhex("deadbeef00112233445566778899aabb")
    ok, d = symbolic_invert(ASM["aesdec xmm0, xmm1"], secret, KEY)
    check("symbolic_aesdec_inversion", ok, d)
    ok, d = symbolic_invert(ASM["aesenclast xmm0, xmm1"], secret, KEY)
    check("symbolic_aesenclast_inversion", ok, d)
    ok, d = symbolic_invert(ASM["aesimc xmm0, xmm0"], secret, None)
    check("symbolic_aesimc_inversion", ok, d)


def test_taint() -> None:
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    ctx.taintRegister(ctx.registers.xmm1)
    ctx.processing(triton.Instruction(0x1000, ASM["aesenc xmm0, xmm1"]))
    check("taint_union_from_round_key", ctx.isRegisterTainted(ctx.registers.xmm0))

    ctx = triton.TritonContext(triton.ARCH.X86_64)
    ctx.taintRegister(ctx.registers.xmm0)
    ctx.processing(triton.Instruction(0x1000, ASM["aesimc xmm0, xmm1"]))
    check("taint_assignment_aesimc_clears", not ctx.isRegisterTainted(ctx.registers.xmm0))


if __name__ == "__main__":
    test_encrypt_decrypt()
    test_vex_upper_zeroing()
    test_symbolic()
    test_taint()
    print("ALL_EXTRA_OK" if not FAILS else f"FAILED: {FAILS}")
    raise SystemExit(1 if FAILS else 0)
