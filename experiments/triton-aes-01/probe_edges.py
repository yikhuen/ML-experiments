"""Edge-case probe for the local AES-NI semantics (Triton issue #1503).

Run after eval_triton.py has rebuilt Triton:
  python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-aes-01/eval_triton.py >/dev/null && python experiments/triton-aes-01/probe_edges.py"
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/opt/triton/build/src/libtriton")
import triton  # noqa: E402
from triton import ARCH, AST_NODE, CALLBACK, EXCEPTION, MODE, Instruction, TritonContext  # noqa: E402

import eval_triton as ev  # noqa: E402  (pure-Python FIPS-197 oracle; main() is guarded)

FAILS: list[str] = []
rng = random.Random(0xAE5)


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def I(b: bytes) -> int:  # noqa: E743
    return int.from_bytes(b, "little")


def B(v: int, n: int = 16) -> bytes:
    return v.to_bytes(n, "little")


SSE = {  # name: (rr opcode xmm0,xmm1 ; rm opcode xmm0,[rax] ; oracle(state, src))
    "aesenc": ("660f38dcc1", "660f38dc00", ev.ref_aesenc),
    "aesenclast": ("660f38ddc1", "660f38dd00", ev.ref_aesenclast),
    "aesdec": ("660f38dec1", "660f38de00", ev.ref_aesdec),
    "aesdeclast": ("660f38dfc1", "660f38df00", ev.ref_aesdeclast),
    "aesimc": ("660f38dbc1", "660f38db00", lambda s, k: ev.ref_aesimc(k)),
    "aeskeygenassist_36": ("660f3adfc136", "660f3adf0036", lambda s, k: ev.ref_aeskeygenassist(k, 0x36)),
}
ROUND_OPS = {k: v for k, v in SSE.items() if k.startswith("aes") and not k.startswith(("aesimc", "aeskeygen"))}


def run(ctx: TritonContext, opcode: bytes, addr: int = 0x1000) -> Instruction:
    inst = Instruction(addr, opcode)
    exc = ctx.processing(inst)
    if exc != EXCEPTION.NO_FAULT:
        raise RuntimeError(f"exception {exc} for {opcode.hex()}")
    return inst


# ---------------------------------------------------------------------------------------------
def probe_modes() -> None:
    pairs = [(rng.randbytes(16), rng.randbytes(16)) for _ in range(6)]
    pairs.append((bytes(16), bytes(16)))
    pairs.append((b"\xff" * 16, b"\xff" * 16))
    modes = [None, MODE.CONSTANT_FOLDING, MODE.AST_OPTIMIZATIONS, MODE.ONLY_ON_SYMBOLIZED,
             MODE.ONLY_ON_TAINTED, MODE.MEMORY_ARRAY, MODE.SYMBOLIZE_LOAD, MODE.TAINT_THROUGH_POINTERS]
    for mode in modes:
        bad = []
        for name, (rr, rm, fn) in SSE.items():
            for form, op in (("rr", rr), ("rm", rm)):
                for s, k in pairs:
                    ctx = TritonContext(ARCH.X86_64)
                    if mode is not None:
                        ctx.setMode(mode, True)
                    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
                    ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k))
                    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400000)
                    ctx.setConcreteMemoryAreaValue(0x400000, k)
                    run(ctx, bytes.fromhex(op))
                    got = B(ctx.getConcreteRegisterValue(ctx.registers.xmm0))
                    if got != fn(s, k):
                        bad.append(f"{name}_{form}")
        check(f"mode_{mode if mode is not None else 'default'}", not bad, ",".join(sorted(set(bad)))[:200])


def probe_edge_vectors() -> None:
    # Zero / all-ones / alternating and S-box fixed-point-ish bytes for all ops, incl. VEX
    vecs = [bytes(16), b"\xff" * 16, b"\xaa\x55" * 8, bytes(range(16)), bytes(range(0xf0, 0x100))]
    bad = []
    for name, (rr, _, fn) in SSE.items():
        for s in vecs:
            for k in vecs:
                ctx = TritonContext(ARCH.X86_64)
                ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
                ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k))
                run(ctx, bytes.fromhex(rr))
                if B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) != fn(s, k):
                    bad.append(name)
    check("edge_vectors_all_ops", not bad, ",".join(sorted(set(bad))))

    # Exhaustive S-box coverage: every byte value through every lane position
    bad = []
    for name in ("aesenclast", "aesdeclast"):
        rr, _, fn = SSE[name]
        for base in range(0, 256, 16):
            s = bytes((base + i) & 0xff for i in range(16))
            for rot in range(16):
                s2 = s[rot:] + s[:rot]
                ctx = TritonContext(ARCH.X86_64)
                ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s2))
                run(ctx, bytes.fromhex(rr))
                if B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) != fn(s2, bytes(16)):
                    bad.append(f"{name}@{base}/{rot}")
    check("sbox_exhaustive_all_lanes", not bad, ",".join(bad[:5]))


def probe_aliasing() -> None:
    s, k = rng.randbytes(16), rng.randbytes(16)
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    run(ctx, bytes.fromhex("660f38dcc0"))  # aesenc xmm0, xmm0
    check("alias_aesenc_xmm0_xmm0", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenc(s, s))

    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k))
    run(ctx, bytes.fromhex("c4e279dcc1"))  # vaesenc xmm0, xmm0, xmm1
    check("alias_vaesenc_xmm0_xmm0_xmm1", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenc(s, k))

    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm2, I(k))
    run(ctx, bytes.fromhex("c4e271dfca"))  # vaesdeclast xmm1, xmm1, xmm2
    check("alias_vaesdeclast_xmm1_xmm1_xmm2", B(ctx.getConcreteRegisterValue(ctx.registers.xmm1)) == ev.ref_aesdeclast(s, k))

    # High registers via REX/VEX: aesenc xmm9, xmm12 ; vaesenc xmm15, xmm14, xmm13
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm9, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm12, I(k))
    run(ctx, bytes.fromhex("66450f38dccc"))
    check("rex_aesenc_xmm9_xmm12", B(ctx.getConcreteRegisterValue(ctx.registers.xmm9)) == ev.ref_aesenc(s, k))

    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm14, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm13, I(k))
    run(ctx, bytes.fromhex("c442 09 dc fd".replace(" ", "")))  # vaesenc xmm15, xmm14, xmm13
    check("vex_aesenc_xmm15_xmm14_xmm13", B(ctx.getConcreteRegisterValue(ctx.registers.xmm15)) == ev.ref_aesenc(s, k))


def probe_memory_forms() -> None:
    s, k = rng.randbytes(16), rng.randbytes(16)

    # SIB + disp8: aesenc xmm0, [rax + rbx*4 + 0x10]
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x500000)
    ctx.setConcreteRegisterValue(ctx.registers.rbx, 3)
    ctx.setConcreteMemoryAreaValue(0x500000 + 12 + 0x10, k)
    inst = run(ctx, bytes.fromhex("660f38dc449810"))
    ok = B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenc(s, k)
    loads = [(m.getAddress(), m.getSize()) for m, _ in inst.getLoadAccess()]
    check("mem_sib_disp8", ok and loads == [(0x50001c, 16)], f"loads={[(hex(a), n) for a, n in loads]}")
    check("mem_no_store_access", len(inst.getStoreAccess()) == 0)

    # RIP-relative: aesdec xmm0, [rip + 0x100] (next ip = 0x1000 + 9)
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteMemoryAreaValue(0x1009 + 0x100, k)
    run(ctx, bytes.fromhex("660f38de0500010000"))
    check("mem_rip_relative", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesdec(s, k))

    # Unaligned m128 (legacy SSE would #GP on hardware; Triton models no alignment faults for SSE)
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400003)
    ctx.setConcreteMemoryAreaValue(0x400003, k)
    run(ctx, bytes.fromhex("660f38dc00"))
    check("mem_unaligned_matches_value", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenc(s, k))

    # VEX memory forms for imc / keygenassist: vaesimc xmm0, [rax] ; vaeskeygenassist xmm0, [rax], 0x80
    for name, op, fn in (("vaesimc_rm", "c4e279db00", lambda: ev.ref_aesimc(k)),
                         ("vaeskeygenassist_rm_80", "c4e379df0080", lambda: ev.ref_aeskeygenassist(k, 0x80)),
                         ("vaesdeclast_rrm", "c4e271df00", lambda: ev.ref_aesdeclast(s, k))):
        ctx = TritonContext(ARCH.X86_64)
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(s))
        ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400000)
        ctx.setConcreteMemoryAreaValue(0x400000, k)
        run(ctx, bytes.fromhex(op))
        check(name, B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == fn())

    # Lazy memory through GET_CONCRETE_MEMORY_VALUE callback (emulator-style on-demand loading)
    seen = []

    def lazy(c, mem):
        a, n = mem.getAddress(), mem.getSize()
        seen.append((a, n))
        for i in range(n):
            if not c.isConcreteMemoryValueDefined(a + i, 1):
                c.setConcreteMemoryValue(a + i, k[(a + i - 0x600000) % 16] if 0x600000 <= a + i < 0x600010 else 0)

    ctx = TritonContext(ARCH.X86_64)
    ctx.addCallback(CALLBACK.GET_CONCRETE_MEMORY_VALUE, lazy)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x600000)
    run(ctx, bytes.fromhex("660f38dd00"))  # aesenclast xmm0, [rax]
    check("lazy_memory_callback", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenclast(s, k)
          and (0x600000, 16) in seen, f"seen={[(hex(a), n) for a, n in seen]}")

    # Register callback fires for the read operands
    reads = []
    ctx = TritonContext(ARCH.X86_64)
    ctx.addCallback(CALLBACK.GET_CONCRETE_REGISTER_VALUE, lambda c, r: reads.append(r.getName()))
    run(ctx, bytes.fromhex("660f38dcc1"))
    check("register_callback_reads", "xmm0" in reads and "xmm1" in reads, str(sorted(set(reads))))


def probe_bookkeeping() -> None:
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.eflags, 0x8d5)  # CF PF AF ZF SF OF set
    flags_before = {f: ctx.getConcreteRegisterValue(getattr(ctx.registers, f)) for f in ("cf", "pf", "af", "zf", "sf", "of")}
    inst = run(ctx, bytes.fromhex("660f38dcc1"))
    flags_after = {f: ctx.getConcreteRegisterValue(getattr(ctx.registers, f)) for f in flags_before}
    written = sorted({r.getName() for r, _ in inst.getWrittenRegisters()})
    read = sorted({r.getName() for r, _ in inst.getReadRegisters()})
    check("flags_untouched", flags_before == flags_after and not any(f in written for f in flags_before),
          f"written={written}")
    check("written_regs", set(written) <= {"xmm0", "rip"} and "xmm0" in written, str(written))
    check("read_regs", {"xmm0", "xmm1"} <= set(read), str(read))
    check("rip_advanced", ctx.getConcreteRegisterValue(ctx.registers.rip) == 0x1005)
    check("disassembly", inst.getDisassembly() == "aesenc xmm0, xmm1", inst.getDisassembly())
    check("not_branch", not inst.isBranch() and not inst.isControlFlow())

    # 32-bit x86: aesenc xmm0, [eax] / vaesenc xmm0, xmm1, xmm2
    s, k = rng.randbytes(16), rng.randbytes(16)
    ctx = TritonContext(ARCH.X86)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.eax, 0x400000)
    ctx.setConcreteMemoryAreaValue(0x400000, k)
    run(ctx, bytes.fromhex("660f38dc00"))
    check("x86_32_aesenc_mem", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesenc(s, k))
    ctx = TritonContext(ARCH.X86)
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm2, I(k))
    run(ctx, bytes.fromhex("c4e271dec2"))
    check("x86_32_vaesdec", B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) == ev.ref_aesdec(s, k))

    # Taint through memory key
    ctx = TritonContext(ARCH.X86_64)
    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400000)
    ctx.taintMemory(triton.MemoryAccess(0x400000, 16))
    run(ctx, bytes.fromhex("660f38dc00"))
    check("taint_from_memory_key", ctx.isRegisterTainted(ctx.registers.xmm0))
    ctx = TritonContext(ARCH.X86_64)
    ctx.taintRegister(ctx.registers.xmm0)
    run(ctx, bytes.fromhex("c4e271dcc2"))  # vaesenc xmm0, xmm1, xmm2: old xmm0 taint must be dropped
    check("taint_vex_dst_overwritten", not ctx.isRegisterTainted(ctx.registers.xmm0))


def probe_wide_forms() -> None:
    # VAES extension: VEX.256 and EVEX.512 forms operate lane-wise on each 128-bit lane
    s = rng.randbytes(64)
    k = rng.randbytes(64)
    for name, op, width, regs in (("vaesenc_ymm", "c4e275dcc2", 32, ("ymm0", "ymm1", "ymm2")),
                                  ("vaesdeclast_ymm", "c4e275dfc2", 32, ("ymm0", "ymm1", "ymm2")),
                                  ("vaesenc_zmm", "62f27548dcc2", 64, ("zmm0", "zmm1", "zmm2"))):
        fn = ev.ref_aesdeclast if "declast" in name else ev.ref_aesenc
        ctx = TritonContext(ARCH.X86_64)
        r = [getattr(ctx.registers, x) for x in regs]
        try:
            ctx.setConcreteRegisterValue(r[1], I(s[:width]))
            ctx.setConcreteRegisterValue(r[2], I(k[:width]))
            inst = Instruction(0x1000, bytes.fromhex(op))
            exc = ctx.processing(inst)
            got = B(ctx.getConcreteRegisterValue(r[0]), width)
            exp = b"".join(fn(s[i:i + 16], k[i:i + 16]) for i in range(0, width, 16))
            check(name, exc == EXCEPTION.NO_FAULT and got == exp, f"exc={exc} dis='{inst.getDisassembly()}'")
        except Exception as e:  # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")


def probe_symbolic() -> None:
    def invert(arch, setup, opcode, var_reg, out_reg, width=128):
        ctx = TritonContext(arch)
        setup(ctx)
        var = ctx.symbolizeRegister(getattr(ctx.registers, var_reg), "x")
        secret = rng.randbytes(width // 8)
        # concrete run on a clone for the target
        c2 = TritonContext(arch)
        setup(c2)
        c2.setConcreteRegisterValue(getattr(c2.registers, var_reg), I(secret))
        for op in opcode:
            run(c2, op)
            run(ctx, op)
        target = c2.getConcreteRegisterValue(getattr(c2.registers, out_reg))
        t0 = time.perf_counter()
        model = ctx.getModel(ctx.getRegisterAst(getattr(ctx.registers, out_reg)) == ctx.getAstContext().bv(target, width))
        dt = time.perf_counter() - t0
        if var.getId() not in model:
            return False, dt, "no model"
        return B(model[var.getId()].getValue(), width // 8) == secret, dt, ""

    k1, k2 = rng.randbytes(16), rng.randbytes(16)

    def keys(ctx):
        ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k1))
        ctx.setConcreteRegisterValue(ctx.registers.xmm2, I(k2))

    cases = [
        ("sym_vaesenc_state_xmm1", ARCH.X86_64, [bytes.fromhex("c4e271dcc2")], "xmm1", "xmm0"),
        ("sym_aesdeclast_x86_32", ARCH.X86, [bytes.fromhex("660f38dfc1")], "xmm0", "xmm0"),
        ("sym_two_rounds_aesenc", ARCH.X86_64, [bytes.fromhex("660f38dcc1"), bytes.fromhex("660f38dcc2")], "xmm0", "xmm0"),
        ("sym_full_dec_round_pair", ARCH.X86_64, [bytes.fromhex("660f38dec1"), bytes.fromhex("660f38dfc2")], "xmm0", "xmm0"),
        ("sym_aesimc_vex", ARCH.X86_64, [bytes.fromhex("c4e279dbc1")], "xmm1", "xmm0"),
    ]
    for name, arch, ops, var, out in cases:
        ok, dt, d = invert(arch, keys, ops, var, out)
        check(name, ok, f"solve={dt:.2f}s {d}")

    # Symbolic round KEY in memory (MEMORY_ARRAY mode): recover key from (state, output)
    ctx = TritonContext(ARCH.X86_64)
    ctx.setMode(MODE.MEMORY_ARRAY, True)
    s, k = rng.randbytes(16), rng.randbytes(16)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400000)
    kv = ctx.symbolizeMemory(triton.MemoryAccess(0x400000, 16), "key")
    run(ctx, bytes.fromhex("660f38dc00"))
    out = ev.ref_aesenc(s, k)
    model = ctx.getModel(ctx.getRegisterAst(ctx.registers.xmm0) == ctx.getAstContext().bv(I(out), 128))
    check("sym_memory_array_key_recovery", kv.getId() in model and B(model[kv.getId()].getValue()) == k)

    # Symbolic pointer (MEMORY_ARRAY): upstream Triton builds the load with a concrete array index
    # for this pattern (even for PXOR), so only require parity with the PXOR control: same
    # symbolization status and a correct concrete value read from the pointed-to buffer.
    def pointer_case(opcode: bytes):
        other = rng.randbytes(16)
        ctx = TritonContext(ARCH.X86_64)
        ctx.setMode(MODE.MEMORY_ARRAY, True)
        ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
        ctx.setConcreteRegisterValue(ctx.registers.xmm3, I(k))
        ctx.setConcreteRegisterValue(ctx.registers.xmm4, I(other))
        ctx.setConcreteRegisterValue(ctx.registers.rbx, 0x400000)
        ctx.setConcreteRegisterValue(ctx.registers.rcx, 0x400100)
        run(ctx, bytes.fromhex("f30f7f1b"), 0x1000)  # movdqu [rbx], xmm3
        run(ctx, bytes.fromhex("f30f7f21"), 0x1004)  # movdqu [rcx], xmm4
        ctx.setConcreteRegisterValue(ctx.registers.rax, 0x400100)
        ctx.symbolizeRegister(ctx.registers.rax, "ptr")
        run(ctx, opcode, 0x1008)
        ast = ctx.getRegisterAst(ctx.registers.xmm0)
        return ast.isSymbolized(), B(ast.evaluate()), other

    ctl_sym, ctl_val, ctl_other = pointer_case(bytes.fromhex("660fef00"))  # pxor xmm0, [rax]
    aes_sym, aes_val, aes_other = pointer_case(bytes.fromhex("660f38dc00"))  # aesenc xmm0, [rax]
    check("sym_memory_array_pointer_parity_with_pxor",
          aes_sym == ctl_sym and ctl_val == bytes(x ^ y for x, y in zip(s, ctl_other)) and aes_val == ev.ref_aesenc(s, aes_other),
          f"isSymbolized aesenc={aes_sym} pxor={ctl_sym}")

    # Keygenassist only depends on X1/X3 bytes; recover those
    ctx = TritonContext(ARCH.X86_64)
    v = ctx.symbolizeRegister(ctx.registers.xmm1, "k")
    src = rng.randbytes(16)
    run(ctx, bytes.fromhex("660f3adfc11b"))
    out = ev.ref_aeskeygenassist(src, 0x1B)
    model = ctx.getModel(ctx.getRegisterAst(ctx.registers.xmm0) == ctx.getAstContext().bv(I(out), 128))
    rec = B(model[v.getId()].getValue()) if v.getId() in model else bytes(16)
    check("sym_keygenassist_x1_x3", rec[4:8] == src[4:8] and rec[12:16] == src[12:16])


def probe_symbolic_path_concrete() -> None:
    # With xmm0/xmm1 symbolized the semantics build the full mux-tree ASTs; their concrete
    # evaluation must agree with the oracle (concrete-only runs use the folded S-box path).
    vex = {"vaesenc": ("c4e271dcc2", ev.ref_aesenc), "vaesdec": ("c4e271dec2", ev.ref_aesdec),
           "vaesenclast": ("c4e271ddc2", ev.ref_aesenclast), "vaesdeclast": ("c4e271dfc2", ev.ref_aesdeclast),
           "vaesimc": ("c4e279dbc1", lambda s, k: ev.ref_aesimc(s)),
           "vaeskeygenassist_02": ("c4e379dfc102", lambda s, k: ev.ref_aeskeygenassist(s, 0x02))}
    bad = []
    for _ in range(16):
        s, k = rng.randbytes(16), rng.randbytes(16)
        for name, (rr, _, fn) in SSE.items():
            ctx = TritonContext(ARCH.X86_64)
            ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
            ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k))
            ctx.symbolizeRegister(ctx.registers.xmm0)
            ctx.symbolizeRegister(ctx.registers.xmm1)
            run(ctx, bytes.fromhex(rr))
            ast = ctx.getRegisterAst(ctx.registers.xmm0)
            if not ast.isSymbolized() or B(ast.evaluate()) != fn(s, k) or B(ctx.getConcreteRegisterValue(ctx.registers.xmm0)) != fn(s, k):
                bad.append(name)
        for name, (op, fn) in vex.items():
            ctx = TritonContext(ARCH.X86_64)
            ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(s))
            ctx.setConcreteRegisterValue(ctx.registers.xmm2, I(k))
            ctx.symbolizeRegister(ctx.registers.xmm1)
            ctx.symbolizeRegister(ctx.registers.xmm2)
            run(ctx, bytes.fromhex(op))
            if B(ctx.getRegisterAst(ctx.registers.xmm0).evaluate()) != fn(s, k):
                bad.append(name)
    check("symbolic_path_concrete_eval_all_ops", not bad, ",".join(sorted(set(bad))))

    # Partially symbolic state: only byte 5 symbolic (pinsrb xmm0, eax, 5) -> other S-boxes fold
    ctx = TritonContext(ARCH.X86_64)
    s, k = rng.randbytes(16), rng.randbytes(16)
    ctx.setConcreteRegisterValue(ctx.registers.xmm0, I(s))
    ctx.setConcreteRegisterValue(ctx.registers.xmm1, I(k))
    ctx.setConcreteRegisterValue(ctx.registers.eax, s[5])
    v = ctx.symbolizeRegister(ctx.registers.al, "b5")
    run(ctx, bytes.fromhex("660f3a20c005"))  # pinsrb xmm0, eax, 5
    run(ctx, bytes.fromhex("660f38ddc1"), 0x1006)  # aesenclast xmm0, xmm1
    a = ctx.getAstContext()
    ast = ctx.getRegisterAst(ctx.registers.xmm0)
    model = ctx.getModel(ast == a.bv(I(ev.ref_aesenclast(s, k)), 128))
    check("partial_symbolic_byte", ast.isSymbolized() and v.getId() in model and model[v.getId()].getValue() == s[5],
          f"ites={len(a.search(ast, AST_NODE.ITE))}")


def probe_ast_size() -> None:
    for name, op in (("aesenc", "660f38dcc1"), ("aesdec", "660f38dec1"), ("aesimc", "660f38dbc1"),
                     ("aeskeygenassist", "660f3adfc101")):
        ctx = TritonContext(ARCH.X86_64)
        ctx.symbolizeRegister(ctx.registers.xmm0, "s")
        ctx.symbolizeRegister(ctx.registers.xmm1, "k")
        run(ctx, bytes.fromhex(op))
        ast = ctx.getRegisterAst(ctx.registers.xmm0)
        a = ctx.getAstContext()
        nodes = len(a.search(ast, AST_NODE.ANY))
        ites = len(a.search(ast, AST_NODE.ITE))
        bvs = len(a.search(ast, AST_NODE.BV))
        t0 = time.perf_counter()
        n = 0
        c = TritonContext(ARCH.X86_64)
        while time.perf_counter() - t0 < 0.5:
            c.processing(Instruction(0x1000, bytes.fromhex(op)))
            n += 1
        print(f"[INFO] {name:16s} dag_nodes={nodes:6d} ite={ites:5d} bv_consts={bvs:5d} concrete={1000 * 0.5 / n:.2f} ms/inst")


if __name__ == "__main__":
    for fn in (probe_modes, probe_edge_vectors, probe_aliasing, probe_memory_forms, probe_bookkeeping,
               probe_wide_forms, probe_symbolic, probe_symbolic_path_concrete, probe_ast_size):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f"crashed: {type(e).__name__}: {e}")
    print("PROBE_OK" if not FAILS else f"PROBE_FAILED: {FAILS}")
    raise SystemExit(1 if FAILS else 0)
