"""Ablation probe: find what limits the fused Triton FP8 block-scaled GEMM.

SCALE_MODE:
  0 = no scales at all          (pure FP8 WGMMA ceiling, numerically wrong)
  1 = scales hoisted out of loop (wrong math; isolates in-loop scale-load cost)
  2 = scales loaded every k-block (correct, current implementation)
  3 = chunked scale load + static unroll over CHUNK k-blocks (correct)
"""
from __future__ import annotations

import inspect
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).parent))
import ref_impl  # noqa: E402

# --------------------------------------------------------------------------- #
print("=" * 72)
print("Triton", triton.__version__, "capability probe")
print("=" * 72)
for name in (
    "make_tensor_descriptor",
    "async_task",
    "range",
    "dot",
    "split",
    "reshape",
):
    obj = getattr(tl, name, None)
    print(f"  tl.{name:24}", "YES" if obj is not None else "NO")
try:
    print("  tl.range signature:", inspect.signature(tl.range.__wrapped__ if hasattr(tl.range, "__wrapped__") else tl.range))
except Exception as e:
    print("  tl.range sig:", e)
for name in ("set_allocator", "Config"):
    print(f"  triton.{name:22}", "YES" if getattr(triton, name, None) is not None else "NO")
try:
    print("  triton.Config signature:", inspect.signature(triton.Config.__init__))
except Exception as e:
    print("  Config sig:", e)
print()


# --------------------------------------------------------------------------- #
@triton.jit
def _abl(
    A, B, SA, SB, C,
    M, N, K,
    stride_am, stride_bn, stride_sam, stride_sbn, stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None]
    sa_ptrs = SA + offs_m * stride_sam
    sb_ptrs = SB + ((pid_n * BLOCK_N) // 128) * stride_sbn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    kb_n = tl.cdiv(K, BLOCK_K)

    if SCALE_MODE == 0:
        for _ in range(0, kb_n):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
    elif SCALE_MODE == 1:
        sa = tl.load(sa_ptrs)
        sb = tl.load(sb_ptrs)
        s = sa * sb
        for _ in range(0, kb_n):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            p = tl.dot(a, b, out_dtype=tl.float32)
            acc += p * s[:, None]
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
    elif SCALE_MODE == 2:
        for kb in range(0, kb_n):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            p = tl.dot(a, b, out_dtype=tl.float32)
            sa = tl.load(sa_ptrs + kb)
            sb = tl.load(sb_ptrs + kb)
            acc += p * (sa[:, None] * sb)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
    else:
        offs_c = tl.arange(0, CHUNK)
        for kb0 in range(0, kb_n, CHUNK):
            # one coalesced-ish chunked load of CHUNK scale columns, then a
            # fully static inner unroll -> scale latency amortised CHUNK-ways
            sa_c = tl.load(sa_ptrs[:, None] + (kb0 + offs_c)[None, :])  # (BM, CHUNK)
            sb_c = tl.load(sb_ptrs + kb0 + offs_c)  # (CHUNK,)
            sc = sa_c * sb_c[None, :]
            for i in tl.static_range(CHUNK):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                p = tl.dot(a, b, out_dtype=tl.float32)
                s = tl.sum(tl.where(offs_c[None, :] == i, sc, 0.0), axis=1)
                acc += p * s[:, None]
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


def run_abl(a, sa, b, sb, mode, bm, bn, stages, warps, chunk=4, gm=8):
    M, K = a.shape
    N = b.shape[0]
    c = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _abl[grid](
        a, b, sa, sb, c, M, N, K,
        a.stride(0), b.stride(0), sa.stride(0), sb.stride(0), c.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, GROUP_M=gm,
        SCALE_MODE=mode, CHUNK=chunk,
        num_stages=stages, num_warps=warps,
    )
    return c


def bench_ms(fn, iters=50):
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


SHAPES = [(512, 4096, 4096, 1), (4096, 4096, 4096, 3), (1024, 7168, 4096, 4)]
CFGS = [
    # bm, bn, stages, warps
    (64, 128, 4, 4),
    (128, 128, 3, 8),
    (128, 128, 4, 8),
    (128, 128, 5, 8),
    (128, 256, 3, 8),
    (128, 256, 4, 8),
]

ref = ref_impl.Model().cuda().eval()
print(f"{'shape':>18} {'mode':>5} {'bm':>4} {'bn':>4} {'st':>3} {'w':>2} {'ms':>9} {'TFLOPS':>8} {'rel':>9}")
print("-" * 80)
with torch.no_grad():
    for M, N, K, seed in SHAPES:
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        out_ref = ref(a, sa, b, sb).float()
        flops = 2.0 * M * N * K
        for mode in (0, 1, 2, 3):
            best = None
            for bm, bn, st, w in CFGS:
                try:
                    o = run_abl(a, sa, b, sb, mode, bm, bn, st, w)
                    rel = float(((o.float() - out_ref).norm() / out_ref.norm()).item())
                    ms = bench_ms(lambda: run_abl(a, sa, b, sb, mode, bm, bn, st, w))
                except Exception as ex:
                    print(f"{f'{M}x{N}x{K}':>18} {mode:>5} {bm:>4} {bn:>4} {st:>3} {w:>2}   ERR {type(ex).__name__}: {str(ex)[:60]}")
                    continue
                tag = ""
                if best is None or ms < best[0]:
                    best = (ms, bm, bn, st, w, rel)
                    tag = ""
                print(f"{f'{M}x{N}x{K}':>18} {mode:>5} {bm:>4} {bn:>4} {st:>3} {w:>2} {ms:9.4f} {flops/(ms*1e9):8.1f} {rel:9.5f}{tag}")
            if best:
                print(f"{'':>18} {'BEST':>5} {best[1]:>4} {best[2]:>4} {best[3]:>3} {best[4]:>2} "
                      f"{best[0]:9.4f} {flops/(best[0]*1e9):8.1f} {best[5]:9.5f}")
            print()
        del a, sa, b, sb, out_ref
        torch.cuda.empty_cache()
