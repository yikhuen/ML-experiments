"""Probe the torch-2.15 scaled-mm API surface + clean GPU-only timings.

Everything is timed inside a cuda graph so CPU dispatch is out of the picture
and we are looking at pure kernel time.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl  # noqa: E402

BF16 = torch.bfloat16
SHAPES = [(512, 4096, 4096, 1), (2048, 4096, 4096, 2), (4096, 4096, 4096, 3), (1024, 7168, 4096, 4)]


def graph_ms(body, iters=50, warmup=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = body()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(4):
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        best = min(best, ev0.elapsed_time(ev1) / iters)
    return best, out, g


print("=" * 90)
print("API surface")
print("=" * 90)
for n in dir(torch):
    if "scaled" in n.lower() and ("mm" in n.lower() or "gemm" in n.lower() or "grouped" in n.lower()):
        print("  torch." + n)
try:
    import torch._C

    for n in dir(torch.ops.aten):
        if "scaled_mm" in n:
            print("  aten::" + n)
except Exception as e:
    print("  aten scan failed", e)
print()
try:
    print("signature:", torch._C._VariableFunctions._scaled_mm.__doc__)
except Exception:
    pass
for mod, name in [("torch", "_scaled_mm"), ("torch", "_scaled_mm_v2")]:
    print(mod, name, hasattr(torch, name))
try:
    import inspect

    print(torch.ops.aten._scaled_mm.default._schema)
except Exception as e:
    print("schema err", e)
try:
    print(torch.ops.aten._scaled_mm_v2.default._schema)
except Exception as e:
    print("v2 schema err", type(e).__name__)
print()

print("=" * 90)
print("layout / flag probes at 2048x4096x4096")
print("=" * 90)
M, N, K = 2048, 4096, 4096
a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=2)
ref = ref_impl.Model().cuda().eval()
with torch.no_grad():
    gold = ref(a, sa, b, sb).float()
kb = K // 128
bt = b.t()
ws = torch.empty((kb, M), device="cuda", dtype=torch.float32)
ws.copy_(sa.t())
sbt = sb.t()


def rel(o):
    return float(((o.float() - gold).norm() / gold.norm()).item())


variants = {}


def add(name, fn):
    try:
        o = fn()
        variants[name] = (rel(o), fn)
        print(f"  {name:<46} rel={rel(o):.5f}  OK")
    except Exception as e:
        print(f"  {name:<46} ERR {type(e).__name__}: {str(e).replace(chr(10),' ')[:70]}")


add("colmajor sa (baseline)", lambda: torch._scaled_mm(a, bt, scale_a=ws.t(), scale_b=sbt, out_dtype=BF16))
add("rowmajor sa direct", lambda: torch._scaled_mm(a, bt, scale_a=sa, scale_b=sbt, out_dtype=BF16))
add("rowmajor sa, sb contig", lambda: torch._scaled_mm(a, bt, scale_a=sa, scale_b=sb.t().contiguous(), out_dtype=BF16))
add(
    "colmajor sa + fast_accum",
    lambda: torch._scaled_mm(a, bt, scale_a=ws.t(), scale_b=sbt, out_dtype=BF16, use_fast_accum=True),
)
add(
    "colmajor sa + bias=None + fa",
    lambda: torch._scaled_mm(a, bt, scale_a=ws.t(), scale_b=sbt, bias=None, out_dtype=BF16, use_fast_accum=True),
)
print()

print("=" * 90)
print("clean GPU time per shape (cuda-graph replay, no CPU in the loop)")
print("=" * 90)
try:
    import kern_triton

    HAVE_T = True
except Exception as e:
    print("no triton kern:", e)
    HAVE_T = False

print(f"{'shape':>18} {'variant':>30} {'us':>9} {'TFLOPS':>9}")
print("-" * 72)
tot = {}
for M, N, K, seed in SHAPES:
    a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
    kb = K // 128
    bt = b.t()
    ws = torch.empty((kb, M), device="cuda", dtype=torch.float32)
    wst, sbt = ws.t(), sb.t()
    flops = 2.0 * M * N * K
    cands = {
        "scaled_mm (copy+gemm)": lambda: (ws.copy_(sa.t()), torch._scaled_mm(a, bt, scale_a=wst, scale_b=sbt, out_dtype=BF16))[1],
        "scaled_mm gemm only": lambda: torch._scaled_mm(a, bt, scale_a=wst, scale_b=sbt, out_dtype=BF16),
        "scaled_mm fa": lambda: torch._scaled_mm(a, bt, scale_a=wst, scale_b=sbt, out_dtype=BF16, use_fast_accum=True),
        "scale copy only": lambda: ws.copy_(sa.t()),
    }
    if HAVE_T:
        cands["triton"] = lambda: kern_triton.gemm(a, sa, b, sb)
    ws.copy_(sa.t())
    for name, fn in cands.items():
        try:
            us, out, g = graph_ms(fn)
            us *= 1e3
            tot.setdefault(name, 0.0)
            tot[name] += us
            tf = flops / (us * 1e6) if "copy only" not in name else 0.0
            print(f"{f'{M}x{N}x{K}':>18} {name:>30} {us:9.2f} {tf:9.1f}")
            del g
        except Exception as e:
            print(f"{f'{M}x{N}x{K}':>18} {name:>30}  ERR {type(e).__name__} {str(e)[:40]}")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

print("\n--- totals us ---")
for k, v in sorted(tot.items(), key=lambda kv: kv[1]):
    print(f"  {k:>30} {v:9.2f} us")
if HAVE_T:
    print("\ntriton best configs:")
    for nm in ("_kb_fp8_gemm", "_kb_fp8_gemm_persistent"):
        k = getattr(kern_triton, nm, None)
        if k is not None and hasattr(k, "best_config"):
            try:
                print(" ", nm, k.cache)
            except Exception:
                pass
