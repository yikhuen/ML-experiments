"""Probe: _scaled_mm fast-accum, scale-transpose overhead, operand swap, CUDA toolchain."""
from __future__ import annotations

import glob
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ref_impl  # noqa: E402


def bench_ms(fn, iters=40):
    for _ in range(10):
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


def colmajor(t):
    return t.t().contiguous().t()


SHAPES = [
    (512, 4096, 4096, 1),
    (2048, 4096, 4096, 2),
    (4096, 4096, 4096, 3),
    (1024, 7168, 4096, 4),
]

ref = ref_impl.Model().cuda().eval()
print("=" * 96)
print("PART 1: _scaled_mm variants")
print("=" * 96)
print(f"{'shape':>16} {'variant':>26} {'ms':>9} {'TFLOPS':>8} {'rel':>9} {'cos':>10} ok")
print("-" * 96)

tot = {}
with torch.no_grad():
    for M, N, K, seed in SHAPES:
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        out_ref = ref(a, sa, b, sb).float()
        flops = 2.0 * M * N * K
        bt = b.t()

        # pre-transposed scales (hoisted out of the timed region) to isolate cost
        sa_cm = colmajor(sa)
        sb_cm = colmajor(sb.t().contiguous())

        variants = {
            "blockwise": lambda: torch._scaled_mm(
                a, bt, scale_a=colmajor(sa), scale_b=colmajor(sb.t().contiguous()),
                out_dtype=torch.bfloat16),
            "blockwise+fastacc": lambda: torch._scaled_mm(
                a, bt, scale_a=colmajor(sa), scale_b=colmajor(sb.t().contiguous()),
                out_dtype=torch.bfloat16, use_fast_accum=True),
            "blockwise[pre-T]": lambda: torch._scaled_mm(
                a, bt, scale_a=sa_cm, scale_b=sb_cm, out_dtype=torch.bfloat16),
            "blockwise[pre-T]+fastacc": lambda: torch._scaled_mm(
                a, bt, scale_a=sa_cm, scale_b=sb_cm, out_dtype=torch.bfloat16,
                use_fast_accum=True),
        }
        # operand-swap: C = (B_dq @ A_dq^T)^T  -> avoids transposing the big s_a
        sa_t_contig = sa.t().contiguous()  # (KB, M) contiguous
        sb_nk = sb.contiguous()  # (NB, KB)
        variants["swap(C^T)"] = lambda: torch._scaled_mm(
            b, a.t(), scale_a=colmajor(sb_nk), scale_b=sa_t_contig,
            out_dtype=torch.bfloat16).t()
        variants["swap(C^T)v2"] = lambda: torch._scaled_mm(
            b, a.t(), scale_a=sb_nk, scale_b=sa_t_contig,
            out_dtype=torch.bfloat16).t()

        for name, fn in variants.items():
            try:
                o = fn()
                of = o.float()
                rel = float(((of - out_ref).norm() / out_ref.norm()).item())
                cos = float(torch.nn.functional.cosine_similarity(
                    of.flatten(), out_ref.flatten(), dim=0).item())
                ok = bool(torch.isfinite(o).all().item() and rel <= 0.015 and cos >= 0.9998
                          and o.shape == out_ref.shape)
                ms = bench_ms(fn)
                tot.setdefault(name, 0.0)
                tot[name] += ms
                print(f"{f'{M}x{N}x{K}':>16} {name:>26} {ms:9.4f} {flops / (ms * 1e9):8.1f} "
                      f"{rel:9.5f} {cos:10.6f} {'OK' if ok else 'BAD'}")
            except Exception as ex:
                tot[name] = float("inf")
                print(f"{f'{M}x{N}x{K}':>16} {name:>26}    ERR {type(ex).__name__}: "
                      f"{str(ex).replace(chr(10), ' ')[:60]}")

        # cost of the scale transposes alone
        t_sa = bench_ms(lambda: colmajor(sa))
        t_sb = bench_ms(lambda: colmajor(sb.t().contiguous()))
        print(f"{'':>16} {'[transpose sa / sb cost]':>26} {t_sa:9.4f} {t_sb:9.4f} ms")
        del a, sa, b, sb, out_ref, bt
        torch.cuda.empty_cache()

print("\n--- totals over 4 shapes (ms) ---")
for k, v in sorted(tot.items(), key=lambda kv: kv[1]):
    print(f"  {k:>26} {v:9.4f}")

print()
print("=" * 96)
print("PART 2: CUDA toolchain for custom kernels")
print("=" * 96)
print("torch.version.cuda:", torch.version.cuda)
print("CUDA_HOME env:", os.environ.get("CUDA_HOME"), "| CUDA_PATH:", os.environ.get("CUDA_PATH"))
for c in ("nvcc", "ptxas"):
    try:
        w = subprocess.run(["which", c], capture_output=True, text=True).stdout.strip()
        print(f"  {c}: {w}")
    except Exception as e:
        print(f"  {c}: {e}")
print("  nvcc candidates:")
for pat in (
    "/usr/local/cuda*/bin/nvcc",
    "/usr/local/lib/python3.11/site-packages/nvidia/**/bin/nvcc",
    "/usr/local/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas",
):
    for p in glob.glob(pat, recursive=True):
        print("   ", p)
print("  cublasLt headers (block-scale enum support?):")
for pat in (
    "/usr/local/cuda*/include/cublasLt.h",
    "/usr/local/lib/python3.11/site-packages/nvidia/**/include/cublasLt.h",
):
    for p in glob.glob(pat, recursive=True):
        txt = Path(p).read_text(errors="ignore")
        has = [k for k in ("BLK128x128", "VEC128_32F", "OUTER_VEC_32F", "MATRIX_SCALE")
               if k in txt]
        print("   ", p, "->", has or "no block-scale enums")
print("  cutlass headers:")
found = False
for pat in (
    "/usr/local/lib/python3.11/site-packages/torch/include/cutlass/**/*.h",
    "/usr/local/lib/python3.11/site-packages/**/cutlass/include/cutlass/cutlass.h",
    "/usr/local/cuda*/include/cutlass/cutlass.h",
):
    for p in glob.glob(pat, recursive=True)[:3]:
        print("   ", p)
        found = True
print("    none" if not found else "")
print("  torch cpp_extension smoke:")
try:
    from torch.utils.cpp_extension import CUDA_HOME

    print("    torch CUDA_HOME =", CUDA_HOME)
except Exception as e:
    print("    ", e)
