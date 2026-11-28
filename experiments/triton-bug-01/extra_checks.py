"""Extra edge-case checks for the local #1352 / #1353 fixes (run on cpp-build after eval_triton.py)."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("TRITON_PREBUILT_ROOT", "/opt/triton"), "build", "src", "libtriton"))
from triton import *  # noqa: E402

results = []

# "Unwritten memory is unconstrained" is only expected with patches/issue-1353-free-initial-memory.patch
# applied; upstream's tested contract (test_smt_array, test_symbolic_array) is zero-initialized memory.
FREE_MEMORY = os.environ.get("TRITON_1353_FREE_MEMORY") == "1"


def check(name, cond, detail="", required=True):
    if required:
        results.append((name, bool(cond)))
    tag = ("PASS" if cond else "FAIL") if required else ("info:yes" if cond else "info:no")
    print(f"{tag} {name} {detail}")


def counting_ctx(arch, array=True, sym_load=True, sym_store=True):
    ctx = TritonContext(arch)
    ctx.setMode(MODE.MEMORY_ARRAY, array)
    ctx.setMode(MODE.SYMBOLIZE_LOAD, sym_load)
    ctx.setMode(MODE.SYMBOLIZE_STORE, sym_store)
    ev = {"get": [], "set": []}
    ctx.addCallback(CALLBACK.GET_CONCRETE_MEMORY_VALUE, lambda c, m: ev["get"].append(m.getAddress()))
    ctx.addCallback(CALLBACK.SET_CONCRETE_MEMORY_VALUE, lambda c, m, v: ev["set"].append(m.getAddress()))
    return ctx, ev


# ---- #1352: callbacks -------------------------------------------------------------------------
# concrete load + store in array mode: both callbacks still fire
ctx, ev = counting_ctx(ARCH.X86_64)
ctx.setConcreteRegisterValue(ctx.registers.rsp, 0x7000)
ctx.processing(Instruction(b"\x48\x89\x04\x24"))  # mov [rsp], rax
ctx.processing(Instruction(b"\x48\x8b\x1c\x24"))  # mov rbx, [rsp]
check("1352 concrete array store fires SET", 0x7000 in ev["set"], ev)
check("1352 concrete array load fires GET", 0x7000 in ev["get"], ev)

# symbolic lea, but SYMBOLIZE_LOAD/STORE off -> index concretized -> concrete access -> callbacks fire
ctx, ev = counting_ctx(ARCH.X86_64, sym_load=False, sym_store=False)
ctx.symbolizeRegister(ctx.registers.rsp)
ctx.processing(Instruction(b"\x48\x89\x04\x24"))
ctx.processing(Instruction(b"\x48\x8b\x1c\x24"))
check("1352 concretized-index accesses still fire callbacks", ev["set"] and ev["get"], ev)

# symbolic lea + SYMBOLIZE_* on: no callbacks, but concrete state still synchronized
ctx, ev = counting_ctx(ARCH.X86_64)
ctx.setConcreteRegisterValue(ctx.registers.rsp, 0x7000)
ctx.setConcreteRegisterValue(ctx.registers.rax, 0x1122334455667788)
ctx.symbolizeRegister(ctx.registers.rsp)
ctx.processing(Instruction(b"\x48\x89\x04\x24"))
ctx.processing(Instruction(b"\x48\x8b\x1c\x24"))
check("1352 symbolic accesses fire no callbacks", not ev["set"] and not ev["get"], ev)
check("1352 concrete memory still synced on symbolic store",
      ctx.getConcreteMemoryValue(MemoryAccess(0x7000, 8), False) == 0x1122334455667788)
check("1352 symbolic load evaluates to stored value",
      ctx.getConcreteRegisterValue(ctx.registers.rbx) == 0x1122334455667788)

# only SYMBOLIZE_STORE on: store silent, load (concretized index) fires GET
ctx, ev = counting_ctx(ARCH.X86_64, sym_load=False, sym_store=True)
ctx.symbolizeRegister(ctx.registers.rsp)
ctx.processing(Instruction(b"\x48\x89\x04\x24"))
ctx.processing(Instruction(b"\x48\x8b\x1c\x24"))
check("1352 mode split: store silent / load fires", not ev["set"] and ev["get"], ev)

# bitvector mode unchanged: callbacks fire even with a symbolized lea
ctx, ev = counting_ctx(ARCH.X86_64, array=False)
ctx.symbolizeRegister(ctx.registers.rsp)
ctx.processing(Instruction(b"\x48\x89\x04\x24"))
ctx.processing(Instruction(b"\x48\x8b\x1c\x24"))
check("1352 bitvector mode unchanged", ev["set"] and ev["get"], ev)

# lazy memory loading through GET callback in array mode still works for concrete loads
ctx = TritonContext(ARCH.X86_64)
ctx.setMode(MODE.MEMORY_ARRAY, True)
ctx.setMode(MODE.SYMBOLIZE_LOAD, True)


def lazy(c, m):
    if not c.isConcreteMemoryValueDefined(m.getAddress(), m.getSize()):
        c.setConcreteMemoryAreaValue(m.getAddress(), bytes(range(1, m.getSize() + 1)))


ctx.addCallback(CALLBACK.GET_CONCRETE_MEMORY_VALUE, lazy)
ctx.setConcreteRegisterValue(ctx.registers.rsi, 0x9000)
ctx.processing(Instruction(b"\x48\x8b\x06"))  # mov rax, [rsi]
rax = ctx.getRegisterAst(ctx.registers.rax)
check("1352 lazy GET loading feeds array (concrete)", ctx.getConcreteRegisterValue(ctx.registers.rax) == 0x0807060504030201)
check("1352 lazy GET loading pins solver value", not ctx.isSat(rax != 0x0807060504030201))

# ---- #1353: memory model --------------------------------------------------------------------
# AArch64 stp/ldp sub-word + partial overlap (strh into a qword)
ctx = TritonContext(ARCH.AARCH64)
ctx.setMode(MODE.MEMORY_ARRAY, True)
ctx.setMode(MODE.SYMBOLIZE_LOAD, True)
ctx.setMode(MODE.SYMBOLIZE_STORE, True)
ctx.symbolizeRegister(ctx.registers.sp)
ctx.setConcreteRegisterValue(ctx.registers.x0, 0xBEEF)
ctx.processing(Instruction(0x1000, bytes.fromhex("E0070079")))  # strh w0, [sp, #2]
ctx.processing(Instruction(0x1004, bytes.fromhex("E10340F9")))  # ldr x1, [sp]
ast = ctx.getAstContext()
x1 = ctx.getRegisterAst(ctx.registers.x1)
check("1353 strh bytes [31:16] pinned", not ctx.isSat(ast.extract(31, 16, x1) != 0xBEEF))
check("1353 strh other bytes free (low)", ctx.isSat(ast.extract(15, 0, x1) != 0), required=FREE_MEMORY)
check("1353 strh other bytes free (high)", ctx.isSat(ast.extract(63, 32, x1) != 0), required=FREE_MEMORY)
check("1353 evaluate unchanged (zero default)", x1.evaluate() == 0xBEEF0000)

# user-concretized memory must stay pinned in the solver
ctx = TritonContext(ARCH.X86_64)
ctx.setMode(MODE.MEMORY_ARRAY, True)
ctx.setMode(MODE.SYMBOLIZE_LOAD, True)
ctx.setConcreteMemoryAreaValue(0x1000, b"\x11\x22\x33\x44\x55\x66\x77\x88")
ctx.setConcreteRegisterValue(ctx.registers.rsi, 0x1000)
ctx.processing(Instruction(b"\x48\x8b\x06"))  # mov rax, [rsi] (concrete address)
rax = ctx.getRegisterAst(ctx.registers.rax)
check("1353 concretized memory pinned", not ctx.isSat(rax != 0x8877665544332211))

# a symbolic-pointer read into a concretized region resolves to the region
ctx = TritonContext(ARCH.X86_64)
ctx.setMode(MODE.MEMORY_ARRAY, True)
ctx.setMode(MODE.SYMBOLIZE_LOAD, True)
ctx.setConcreteMemoryAreaValue(0x1000, b"\xAA\xBB\xCC\xDD")
ctx.setConcreteRegisterValue(ctx.registers.rsi, 0x1000)
ctx.symbolizeRegister(ctx.registers.rsi)
ctx.processing(Instruction(b"\x8b\x06"))  # mov eax, [rsi]
eax = ctx.getRegisterAst(ctx.registers.eax)
pin = ctx.getAstContext().land([ctx.getRegisterAst(ctx.registers.rsi) == 0x1000, eax != 0xDDCCBBAA])
check("1353 sym ptr hits concretized value at current rsi", not ctx.isSat(pin))

# AST <-> z3 round trip with the free initial array
try:
    ctx = TritonContext(ARCH.X86_64)
    ctx.setMode(MODE.MEMORY_ARRAY, True)
    ctx.setMode(MODE.SYMBOLIZE_LOAD, True)
    ctx.symbolizeRegister(ctx.registers.rsi)
    ctx.processing(Instruction(b"\x8b\x06"))
    eax = ctx.getRegisterAst(ctx.registers.eax)
    s = ctx.simplify(ctx.getAstContext().unroll(eax), solver=True)
    check("1353 z3 simplify round-trip", s is not None, str(s)[:80])
except Exception as e:  # pragma: no cover
    check("1353 z3 simplify round-trip", False, f"{type(e).__name__}: {e}")

# evaluateAstViaSolver stays consistent with Triton's concrete evaluator
try:
    v = ctx.evaluateAstViaSolver(eax)
    check("1353 evaluateAstViaSolver == evaluate", v == eax.evaluate(), (v, eax.evaluate()))
except Exception as e:  # pragma: no cover
    check("1353 evaluateAstViaSolver == evaluate", False, f"{type(e).__name__}: {e}")

ok = all(r for _, r in results)
print(f"extra_checks: {sum(r for _, r in results)}/{len(results)} ok={ok}")
