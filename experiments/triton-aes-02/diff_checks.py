"""Differential + mode-fidelity checks for the AES-NI semantics (run after eval_triton.py rebuilds Triton).

1. Unicorn (QEMU TCG, independent oracle) vs Triton for every SSE AES-NI instruction, with REX-extended
   registers, dst == src aliasing, SIB/displacement memory operands, and several Triton modes. Compares
   all 16 XMM registers, RFLAGS and RIP, and checks the recorded load/store accesses.
2. Z3 evaluation of each produced AST (`evaluateAstViaSolver`) agrees with Triton's native evaluator.
3. Symbolic inversion through a symbolic *memory* operand (aesenc xmm0, [rax]) incl. MEMORY_ARRAY mode.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
PREBUILT = Path(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton"))
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(PREBUILT / "build" / "src" / "libtriton"))

import triton  # noqa: E402
from unicorn import UC_ARCH_X86, UC_MODE_64, Uc  # noqa: E402
from unicorn import x86_const as U  # noqa: E402
from eval_triton import ref_aesenc  # noqa: E402

CODE = 0x100000
DATA = 0x400000
GPRS = ["rax", "rbx", "rcx", "rdx", "rsi", "rdi"]

# (name, opcode). Memory forms address DATA via rax/rbx/rsi/rdi (all set to 16-byte aligned addresses).
OPS = [
    ("aesenc xmm0, xmm1", "660f38dcc1"),
    ("aesenc xmm0, xmm0", "660f38dcc0"),
    ("aesenc xmm9, xmm3", "66440f38dccb"),
    ("aesenc xmm2, xmm12", "66410f38dcd4"),
    ("aesenc xmm1, [rax+rbx*2+0x10]", "660f38dc4c5810"),
    ("aesenclast xmm15, xmm14", "66450f38ddfe"),
    ("aesenclast xmm4, [rsi]", "660f38dd26"),
    ("aesdec xmm6, xmm6", "660f38def6"),
    ("aesdec xmm3, [rdi+0x20]", "660f38de5f20"),
    ("aesdeclast xmm8, xmm0", "66440f38dfc0"),
    ("aesdeclast xmm0, [rax]", "660f38df00"),
    ("aesimc xmm11, xmm5", "66440f38dbdd"),
    ("aesimc xmm7, [rdi+0x10]", "660f38db7f10"),
    ("aeskeygenassist xmm5, [rsi], 0x36", "660f3adf2e36"),
    ("aeskeygenassist xmm13, xmm2, 0xff", "66440f3adfea" + "ff"),
    ("aeskeygenassist xmm1, xmm1, 0x00", "660f3adfc900"),
]

MODE_SETS = {
    "default": {},
    "ast_opt+fold": {"AST_OPTIMIZATIONS": True, "CONSTANT_FOLDING": True},
    "memory_array": {"MEMORY_ARRAY": True},
    "only_on_symbolized": {"ONLY_ON_SYMBOLIZED": True},
}

results: dict[str, dict] = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    results[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def make_state(rng: random.Random) -> dict:
    gprs = {r: 0 for r in GPRS}
    gprs.update(rax=DATA, rbx=0x18, rsi=DATA + 0x100, rdi=DATA + 0x200)  # rax+rbx*2+0x10 = DATA+0x40
    return {
        "xmm": [rng.getrandbits(128) for _ in range(16)],
        "gpr": gprs,
        "mem": rng.randbytes(0x400),
        "rflags": 0x202 | (rng.getrandbits(1) * 0x1) | (rng.getrandbits(1) * 0x40) | (rng.getrandbits(1) * 0x800),
    }


def run_unicorn(opcode: bytes, st: dict) -> dict:
    mu = Uc(UC_ARCH_X86, UC_MODE_64)
    mu.mem_map(CODE, 0x1000)
    mu.mem_map(DATA, 0x1000)
    mu.mem_write(CODE, opcode)
    mu.mem_write(DATA, st["mem"])
    for i, v in enumerate(st["xmm"]):
        mu.reg_write(getattr(U, f"UC_X86_REG_XMM{i}"), v)
    for r, v in st["gpr"].items():
        mu.reg_write(getattr(U, f"UC_X86_REG_{r.upper()}"), v)
    mu.reg_write(U.UC_X86_REG_RFLAGS, st["rflags"])
    mu.emu_start(CODE, CODE + len(opcode))
    return {
        "xmm": [mu.reg_read(getattr(U, f"UC_X86_REG_XMM{i}")) for i in range(16)],
        "rflags": mu.reg_read(U.UC_X86_REG_RFLAGS),
        "rip": mu.reg_read(U.UC_X86_REG_RIP),
        "mem": bytes(mu.mem_read(DATA, 0x400)),
    }


def run_triton(opcode: bytes, st: dict, modes: dict):
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    for m, on in modes.items():
        ctx.setMode(getattr(triton.MODE, m), on)
    for i, v in enumerate(st["xmm"]):
        ctx.setConcreteRegisterValue(getattr(ctx.registers, f"xmm{i}"), v)
    for r, v in st["gpr"].items():
        ctx.setConcreteRegisterValue(getattr(ctx.registers, r), v)
    ctx.setConcreteRegisterValue(ctx.registers.eflags, st["rflags"])
    ctx.setConcreteMemoryAreaValue(DATA, st["mem"])
    inst = triton.Instruction(CODE, opcode)
    exc = ctx.processing(inst)
    out = {
        "exc": exc,
        "xmm": [ctx.getConcreteRegisterValue(getattr(ctx.registers, f"xmm{i}")) for i in range(16)],
        "rflags": ctx.getConcreteRegisterValue(ctx.registers.eflags),
        "rip": ctx.getConcreteRegisterValue(ctx.registers.rip),
        "mem": ctx.getConcreteMemoryAreaValue(DATA, 0x400),
    }
    return ctx, inst, out


def main() -> None:
    rng = random.Random(0x1503)
    trials = 24

    # 1. Unicorn differential across modes
    for name, hexop in OPS:
        opcode = bytes.fromhex(hexop)
        is_mem = "[" in name
        for mode_name, modes in MODE_SETS.items():
            ok, detail = True, ""
            for _ in range(trials):
                st = make_state(rng)
                exp = run_unicorn(opcode, st)
                ctx, inst, got = run_triton(opcode, st, modes)
                if got["exc"] != triton.EXCEPTION.NO_FAULT:
                    ok, detail = False, f"exc={got['exc']}"
                    break
                for key in ("xmm", "rflags", "rip", "mem"):
                    if got[key] != exp[key]:
                        diff = key
                        if key == "xmm":
                            diff += str([i for i in range(16) if got["xmm"][i] != exp["xmm"][i]])
                        ok, detail = False, f"mismatch on {diff}"
                        break
                if not ok:
                    break
                loads = inst.getLoadAccess()
                # ONLY_ON_SYMBOLIZED: IrBuilder::postIrInit prunes every unsymbolized access, for all instructions
                expect_load = is_mem and mode_name != "only_on_symbolized"
                if mode_name == "only_on_symbolized" and loads:
                    ok, detail = False, "unsymbolized load not pruned"
                    break
                if expect_load and not (len(loads) == 1 and loads[0][0].getSize() == 16):
                    ok, detail = False, f"load_access={[(m.getAddress(), m.getSize()) for m, _ in loads]}"
                    break
                if inst.getStoreAccess() or (not is_mem and loads):
                    ok, detail = False, "unexpected memory access"
                    break
                # 2. Z3 evaluation agrees with Triton's evaluator on the written register
                if mode_name == "default" and _ == 0:
                    se = inst.getSymbolicExpressions()
                    if len(se) < 1:
                        ok, detail = False, "no symbolic expressions"
                        break
                    node = se[0].getAst()
                    if ctx.evaluateAstViaSolver(node) != node.evaluate():
                        ok, detail = False, "z3 eval != triton eval"
                        break
            check(f"unicorn[{mode_name}] {name}", ok, detail)

    # 3. Symbolic memory operand inversion: aesenc xmm0, [rax] with the *key* in symbolic memory
    for mode_name in ("default", "memory_array"):
        ctx = triton.TritonContext(triton.ARCH.X86_64)
        if mode_name == "memory_array":
            ctx.setMode(triton.MODE.MEMORY_ARRAY, True)
        state = rng.randbytes(16)
        key = rng.randbytes(16)
        ctx.setConcreteRegisterValue(ctx.registers.xmm0, int.from_bytes(state, "little"))
        ctx.setConcreteRegisterValue(ctx.registers.rax, DATA)
        ctx.setConcreteMemoryAreaValue(DATA, key)
        var = ctx.symbolizeMemory(triton.MemoryAccess(DATA, 16), "key")
        exc = ctx.processing(triton.Instruction(CODE, bytes.fromhex("660f38dc00")))
        target = ref_aesenc(state, key)
        ast = ctx.getAstContext()
        out_ast = ctx.getRegisterAst(ctx.registers.xmm0)
        m = ctx.getModel(out_ast == ast.bv(int.from_bytes(target, "little"), 128))
        got = m[var.getId()].getValue().to_bytes(16, "little") if m and var.getId() in m else b""
        check(f"symbolic_mem_key_recovery[{mode_name}]", exc == triton.EXCEPTION.NO_FAULT and got == key,
              f"exc={exc} recovered={got.hex()}")

    # 4. ONLY_ON_SYMBOLIZED keeps the load + expression when the memory operand is symbolic
    ctx = triton.TritonContext(triton.ARCH.X86_64)
    ctx.setMode(triton.MODE.ONLY_ON_SYMBOLIZED, True)
    ctx.setConcreteRegisterValue(ctx.registers.rsi, DATA)
    ctx.symbolizeMemory(triton.MemoryAccess(DATA, 16), "k")
    inst = triton.Instruction(CODE, bytes.fromhex("660f38dd26"))  # aesenclast xmm4, [rsi]
    exc = ctx.processing(inst)
    loads = inst.getLoadAccess()
    kept = (exc == triton.EXCEPTION.NO_FAULT and len(loads) == 1 and loads[0][0].getSize() == 16
            and len(inst.getSymbolicExpressions()) >= 1 and ctx.getRegisterAst(ctx.registers.xmm4).isSymbolized())
    check("only_on_symbolized_keeps_symbolic_load", kept, f"loads={len(loads)} exprs={len(inst.getSymbolicExpressions())}")

    passed = sum(1 for v in results.values() if v["ok"])
    summary = {"passed": passed, "total": len(results), "results": results}
    (EXP_DIR / "diff_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"diff checks: {passed}/{len(results)}")


if __name__ == "__main__":
    main()
