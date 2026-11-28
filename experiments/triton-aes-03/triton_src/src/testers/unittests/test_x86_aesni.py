#!/usr/bin/env python3
# coding: utf-8
"""Test the x86 AES-NI semantics (AESENC, AESENCLAST, AESDEC, AESDECLAST, AESIMC,
AESKEYGENASSIST and the VEX VAES* forms) against the FIPS-197 reference flow."""

import random
import unittest

from triton import ARCH, EXCEPTION, Instruction, TritonContext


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


def gf_mul(a, b):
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


def shift_rows(s, inverse=False):
    out = bytearray(16)
    for r in range(4):
        for c in range(4):
            out[r + 4 * c] = s[r + 4 * ((c - r if inverse else c + r) % 4)]
    return bytes(out)


def mix_columns(s, inverse=False):
    m = (14, 11, 13, 9) if inverse else (2, 3, 1, 1)
    out = bytearray(16)
    for c in range(4):
        col = s[4 * c:4 * c + 4]
        for r in range(4):
            acc = 0
            for i in range(4):
                acc ^= gf_mul(col[i], m[(i - r) % 4])
            out[4 * c + r] = acc
    return bytes(out)


def xor16(a, b):
    return bytes(x ^ y for x, y in zip(a, b))


def ref_aesenc(s, k, last=False):
    t = bytes(SBOX[b] for b in shift_rows(s))
    return xor16(t if last else mix_columns(t), k)


def ref_aesdec(s, k, last=False):
    t = bytes(INV_SBOX[b] for b in shift_rows(s, inverse=True))
    return xor16(t if last else mix_columns(t, inverse=True), k)


def ref_aeskeygenassist(src, rcon):
    def sub(w):
        return bytes(SBOX[b] for b in w)

    x1, x3 = sub(src[4:8]), sub(src[12:16])
    return bytes((x1[0], x1[1], x1[2], x1[3],
                  x1[1] ^ rcon, x1[2], x1[3], x1[0],
                  x3[0], x3[1], x3[2], x3[3],
                  x3[1] ^ rcon, x3[2], x3[3], x3[0]))


def key_expansion(key):
    """FIPS-197 AES-128 key schedule, used to drive a full encryption."""
    w = [list(key[4 * i:4 * i + 4]) for i in range(4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = [SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = ((rcon << 1) ^ 0x1B) & 0xFF if rcon & 0x80 else rcon << 1
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return [bytes(sum(w[4 * r:4 * r + 4], [])) for r in range(11)]


class TestX86AesNi(unittest.TestCase):

    """Check AES-NI concrete semantics, both register and memory operand forms."""

    MEM = 0x500000

    def run_inst(self, code, regs, mem=None, out="xmm0"):
        ctx = TritonContext(ARCH.X86_64)
        for reg, value in regs.items():
            ctx.setConcreteRegisterValue(getattr(ctx.registers, reg), int.from_bytes(value, "little"))
        if mem is not None:
            ctx.setConcreteRegisterValue(ctx.registers.rax, self.MEM)
            ctx.setConcreteMemoryAreaValue(self.MEM, mem)
        self.assertEqual(ctx.processing(Instruction(0x400000, code)), EXCEPTION.NO_FAULT)
        return ctx.getConcreteRegisterValue(getattr(ctx.registers, out)).to_bytes(16, "little")

    def vectors(self, n=16):
        rng = random.Random(1197)
        # FIPS-197 round-1 state/key first, then pseudo-random pairs.
        yield bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808"), bytes.fromhex("a0fafe1788542cb123a339392a6c7605")
        for _ in range(n):
            yield bytes(rng.randrange(256) for _ in range(16)), bytes(rng.randrange(256) for _ in range(16))

    def test_aesenc(self):
        for s, k in self.vectors():
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdc\xc1", {"xmm0": s, "xmm1": k}), ref_aesenc(s, k))
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdc\x00", {"xmm0": s}, mem=k), ref_aesenc(s, k))

    def test_aesenclast(self):
        for s, k in self.vectors():
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdd\xc1", {"xmm0": s, "xmm1": k}), ref_aesenc(s, k, True))
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdd\x00", {"xmm0": s}, mem=k), ref_aesenc(s, k, True))

    def test_aesdec(self):
        for s, k in self.vectors():
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xde\xc1", {"xmm0": s, "xmm1": k}), ref_aesdec(s, k))
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xde\x00", {"xmm0": s}, mem=k), ref_aesdec(s, k))

    def test_aesdeclast(self):
        for s, k in self.vectors():
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdf\xc1", {"xmm0": s, "xmm1": k}), ref_aesdec(s, k, True))
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdf\x00", {"xmm0": s}, mem=k), ref_aesdec(s, k, True))

    def test_aesimc(self):
        for s, k in self.vectors():
            # AESIMC does not read its destination.
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdb\xc1", {"xmm0": s, "xmm1": k}),
                             mix_columns(k, inverse=True))
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdb\x00", {"xmm0": s}, mem=k),
                             mix_columns(k, inverse=True))

    def test_aeskeygenassist(self):
        for s, k in self.vectors(4):
            for rcon in (0x00, 0x01, 0x02, 0x1B, 0x36, 0x80, 0xFF):
                self.assertEqual(self.run_inst(bytes((0x66, 0x0F, 0x3A, 0xDF, 0xC1, rcon)), {"xmm0": s, "xmm1": k}),
                                 ref_aeskeygenassist(k, rcon))
                self.assertEqual(self.run_inst(bytes((0x66, 0x0F, 0x3A, 0xDF, 0x00, rcon)), {"xmm0": s}, mem=k),
                                 ref_aeskeygenassist(k, rcon))

    def test_vex_forms_match_sse(self):
        """VEX.128 VAES* must produce exactly what the SSE encoding produces."""
        pairs = (
            (b"\x66\x0f\x38\xdc\xc1", b"\xc4\xe2\x71\xdc\xc2"),  # aesenc     / vaesenc
            (b"\x66\x0f\x38\xdd\xc1", b"\xc4\xe2\x71\xdd\xc2"),  # aesenclast / vaesenclast
            (b"\x66\x0f\x38\xde\xc1", b"\xc4\xe2\x71\xde\xc2"),  # aesdec     / vaesdec
            (b"\x66\x0f\x38\xdf\xc1", b"\xc4\xe2\x71\xdf\xc2"),  # aesdeclast / vaesdeclast
        )
        for s, k in self.vectors(8):
            for sse, vex in pairs:
                self.assertEqual(self.run_inst(sse, {"xmm0": s, "xmm1": k}),
                                 self.run_inst(vex, {"xmm0": bytes(16), "xmm1": s, "xmm2": k}))

    def test_vaesimc(self):
        for s, k in self.vectors(8):
            self.assertEqual(self.run_inst(b"\xc4\xe2\x79\xdb\xc1", {"xmm0": bytes(16), "xmm1": s}),
                             mix_columns(s, inverse=True))

    def test_vaeskeygenassist(self):
        for s, k in self.vectors(4):
            for rcon in (0x01, 0x02, 0x40):
                self.assertEqual(self.run_inst(bytes((0xC4, 0xE3, 0x79, 0xDF, 0xC1, rcon)),
                                               {"xmm0": bytes(16), "xmm1": s}),
                                 ref_aeskeygenassist(s, rcon))

    def test_vex_does_not_clobber_sources(self):
        ctx = TritonContext(ARCH.X86_64)
        s, k = bytes(range(16)), bytes(range(16, 32))
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(s, "little"))
        ctx.setConcreteRegisterValue(ctx.registers.xmm2, int.from_bytes(k, "little"))
        self.assertEqual(ctx.processing(Instruction(0x400000, b"\xc4\xe2\x71\xdc\xc2")), EXCEPTION.NO_FAULT)
        self.assertEqual(ctx.getConcreteRegisterValue(ctx.registers.xmm1).to_bytes(16, "little"), s)
        self.assertEqual(ctx.getConcreteRegisterValue(ctx.registers.xmm2).to_bytes(16, "little"), k)

    def test_full_aes128_encryption(self):
        """Drive a complete FIPS-197 AES-128 block encryption through the semantics."""
        pt = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
        key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
        expected = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

        rk = key_expansion(key)
        state = xor16(pt, rk[0])
        for r in range(1, 10):
            state = self.run_inst(b"\x66\x0f\x38\xdc\xc1", {"xmm0": state, "xmm1": rk[r]})
        state = self.run_inst(b"\x66\x0f\x38\xdd\xc1", {"xmm0": state, "xmm1": rk[10]})
        self.assertEqual(state, expected)

    def test_aesimc_inverts_mixcolumns(self):
        """AESIMC must be the exact inverse of the MixColumns step of AESENC."""
        rng = random.Random(4242)
        for _ in range(8):
            x = bytes(rng.randrange(256) for _ in range(16))
            # Choose a pre-state whose ShiftRows+SubBytes equals x, so AESENC with a
            # zero round key yields MixColumns(x) exactly.
            pre = bytearray(16)
            perm = shift_rows(bytes(range(16)))
            for i in range(16):
                pre[perm[i]] = INV_SBOX[x[i]]
            mixed = self.run_inst(b"\x66\x0f\x38\xdc\xc1", {"xmm0": bytes(pre), "xmm1": bytes(16)})
            self.assertEqual(self.run_inst(b"\x66\x0f\x38\xdb\xc1", {"xmm0": bytes(16), "xmm1": mixed}), x)

    def test_taint_propagation(self):
        ctx = TritonContext(ARCH.X86_64)
        ctx.taintRegister(ctx.registers.xmm1)
        self.assertEqual(ctx.processing(Instruction(0x400000, b"\x66\x0f\x38\xdc\xc1")), EXCEPTION.NO_FAULT)
        self.assertTrue(ctx.isRegisterTainted(ctx.registers.xmm0))

        ctx = TritonContext(ARCH.X86_64)
        self.assertEqual(ctx.processing(Instruction(0x400000, b"\x66\x0f\x38\xdc\xc1")), EXCEPTION.NO_FAULT)
        self.assertFalse(ctx.isRegisterTainted(ctx.registers.xmm0))


class TestX86AesNiSymbolic(unittest.TestCase):

    """Check that the AES-NI semantics stay symbolic and are SMT-invertible."""

    def test_output_is_symbolized(self):
        ctx = TritonContext(ARCH.X86_64)
        ctx.symbolizeRegister(ctx.registers.xmm0, "state")
        self.assertEqual(ctx.processing(Instruction(0x400000, b"\x66\x0f\x38\xdc\xc1")), EXCEPTION.NO_FAULT)
        ast = ctx.getRegisterAst(ctx.registers.xmm0)
        self.assertTrue(ast.isSymbolized())
        self.assertEqual(ast.getBitvectorSize(), 128)

    def _recover(self, code, expected_out):
        ctx = TritonContext(ARCH.X86_64)
        var = ctx.symbolizeRegister(ctx.registers.xmm0, "state")
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, int.from_bytes(self.KEY, "little"))
        self.assertEqual(ctx.processing(Instruction(0x400000, code)), EXCEPTION.NO_FAULT)
        ast = ctx.getRegisterAst(ctx.registers.xmm0)
        actx = ctx.getAstContext()
        model = ctx.getModel(ast == actx.bv(int.from_bytes(expected_out, "little"), 128))
        self.assertIn(var.getId(), model)
        return model[var.getId()].getValue().to_bytes(16, "little")

    STATE = bytes.fromhex("00112233445566778899aabbccddeeff")
    KEY = bytes.fromhex("0f1e2d3c4b5a69788796a5b4c3d2e1f0")

    def test_smt_inversion_aesenc(self):
        self.assertEqual(self._recover(b"\x66\x0f\x38\xdc\xc1", ref_aesenc(self.STATE, self.KEY)), self.STATE)

    def test_smt_inversion_aesenclast(self):
        self.assertEqual(self._recover(b"\x66\x0f\x38\xdd\xc1", ref_aesenc(self.STATE, self.KEY, True)), self.STATE)

    def test_smt_inversion_aesdeclast(self):
        self.assertEqual(self._recover(b"\x66\x0f\x38\xdf\xc1", ref_aesdec(self.STATE, self.KEY, True)), self.STATE)

    def test_smt_recovers_round_key(self):
        """Solving for the round key is linear in the output, so it must also work."""
        ctx = TritonContext(ARCH.X86_64)
        var = ctx.symbolizeRegister(ctx.registers.xmm1, "roundkey")
        ctx.setConcreteRegisterValue(ctx.registers.xmm0, int.from_bytes(self.STATE, "little"))
        self.assertEqual(ctx.processing(Instruction(0x400000, b"\x66\x0f\x38\xdc\xc1")), EXCEPTION.NO_FAULT)
        ast = ctx.getRegisterAst(ctx.registers.xmm0)
        actx = ctx.getAstContext()
        expected = ref_aesenc(self.STATE, self.KEY)
        model = ctx.getModel(ast == actx.bv(int.from_bytes(expected, "little"), 128))
        self.assertIn(var.getId(), model)
        self.assertEqual(model[var.getId()].getValue().to_bytes(16, "little"), self.KEY)


if __name__ == "__main__":
    unittest.main()
