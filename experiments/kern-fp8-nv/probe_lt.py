"""Diagnose cuBLASLt block-scale support, then benchmark the fused one-op path."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kern_cublaslt as lt  # noqa: E402
import ref_impl  # noqa: E402

print("building extension ...", flush=True)
mod = lt.load(verbose=False)
if mod is None:
    print("BUILD FAILED:", lt.error())
    raise SystemExit(1)
print("build OK\n")

STATUS = {
    0: "SUCCESS", 1: "NOT_INITIALIZED", 3: "ALLOC_FAILED", 7: "INVALID_VALUE",
    8: "ARCH_MISMATCH", 11: "MAPPING_ERROR", 13: "EXECUTION_FAILED",
    14: "INTERNAL_ERROR", 15: "NOT_SUPPORTED", 16: "LICENSE_ERROR", -99: "threw",
}
NAMES = {-1: "unset", 0: "SCALAR", 3: "OUTER_VEC", 4: "VEC128", 5: "BLK128x128"}

print("=" * 88)
print("PART 1: which (A_mode, B_mode) pairs does cublasLt accept? [M=4096,N=4096,K=4096]")
print("=" * 88)
print(f"{'A_mode':>12} {'B_mode':>12} {'dtype':>6} {'status':>18} {'n_algos':>8}")
print("-" * 88)
for am, bm, dt in itertools.product((-1, 0, 3, 4, 5), (-1, 0, 3, 4, 5), (0,)):
    st, n = mod.lt_probe(4096, 4096, 4096, am, bm, 0, dt)
    if n > 0 or st == 0:
        tag = "  <<< USABLE"
    else:
        tag = ""
    if st != 15 or n > 0:  # hide the sea of NOT_SUPPORTED
        print(f"{NAMES.get(am, am):>12} {NAMES.get(bm, bm):>12} {dt:>6} "
              f"{STATUS.get(st, st):>18} {n:>8}{tag}")
print("  (rows omitted => NOT_SUPPORTED with 0 algos)")

print()
print("=" * 88)
print("PART 2: scale-mode support vs output dtype and fast_accum")
print("=" * 88)
for dt, dtn in ((0, "bf16"), (1, "fp16"), (2, "fp32")):
    for fa in (0, 1):
        st, n = mod.lt_probe(4096, 4096, 4096, 3, 5, fa, dt)
        st2, n2 = mod.lt_probe(4096, 4096, 4096, 0, 0, fa, dt)
        print(f"  out={dtn:>4} fast_accum={fa}:  OUTER_VEC/BLK128 -> {STATUS.get(st, st)}/{n}"
              f"   |  SCALAR/SCALAR -> {STATUS.get(st2, st2)}/{n2}")

print()
print("=" * 88)
print("PART 3: fused one-op CUTLASS path (transpose + _scaled_mm inside one C++ call)")
print("=" * 88)


def bench_ms(fn, iters=40):
    for _ in range(12):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def gpu_ms(fn, n=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


SHAPES = [
    (512, 4096, 4096, 1),
    (2048, 4096, 4096, 2),
    (4096, 4096, 4096, 3),
    (1024, 7168, 4096, 4),
]
ref = ref_impl.Model().cuda().eval()
tot = {}
print(f"{'shape':>16} {'variant':>26} {'wall ms':>9} {'gpu ms':>9} {'TFLOPS':>8} {'rel':>9} ok")
print("-" * 94)
with torch.no_grad():
    for M, N, K, seed in SHAPES:
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        out_ref = ref(a, sa, b, sb).float()
        flops = 2.0 * M * N * K
        bt = b.t()
        sb_v = sb.t()
        sa_pre = sa.t().contiguous()
        sa_buf = torch.empty((K // 128, M), device=a.device, dtype=torch.float32)

        def py_two_op():
            sa_buf.copy_(sa.t())
            return torch._scaled_mm(a, bt, scale_a=sa_buf.t(), scale_b=sb_v,
                                    out_dtype=torch.bfloat16)

        variants = {
            "fused 1-op (C++)": lambda: mod.fused_scaled_mm(a, sa, b, sb, False),
            "python 2-op (copy_)": py_two_op,
            "python PRE-T (floor)": lambda: torch._scaled_mm(
                a, bt, scale_a=sa_pre.t(), scale_b=sb_v, out_dtype=torch.bfloat16),
        }
        for name, fn in variants.items():
            try:
                o = fn()
                rel = float(((o.float() - out_ref).norm() / out_ref.norm()).item())
                cos = float(torch.nn.functional.cosine_similarity(
                    o.float().flatten(), out_ref.flatten(), dim=0).item())
                ok = bool(torch.isfinite(o).all().item() and rel <= 0.015 and cos >= 0.9998
                          and o.shape == out_ref.shape and o.dtype == torch.bfloat16)
                w, g = bench_ms(fn), gpu_ms(fn)
                tot.setdefault(name, 0.0)
                tot[name] += w
                print(f"{f'{M}x{N}x{K}':>16} {name:>26} {w:9.4f} {g:9.4f} "
                      f"{flops / (g * 1e9):8.1f} {rel:9.5f} {'OK' if ok else 'BAD'}")
            except Exception as ex:
                tot[name] = float("inf")
                print(f"{f'{M}x{N}x{K}':>16} {name:>26}   ERR {type(ex).__name__}: "
                      f"{str(ex).replace(chr(10), ' ')[:44]}")
        del a, sa, b, sb, out_ref, bt
        torch.cuda.empty_cache()

print("\n--- wall totals (ms), ref = 1.519 ms ---")
for k, v in sorted(tot.items(), key=lambda kv: kv[1]):
    print(f"  {k:>26} {v:9.4f}   speedup {1.519 / v:5.2f}x")
