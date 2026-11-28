"""Probe torch._scaled_mm_v2: recipes, swizzles, accepted scale layouts, speed."""

from __future__ import annotations

import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl  # noqa: E402

BF16 = torch.bfloat16

ST = F.ScalingType
SW = F.SwizzleType
print("ScalingType members:")
for n in dir(ST):
    if not n.startswith("_"):
        try:
            print(f"   {n} = {getattr(ST, n).value}")
        except Exception:
            print(f"   {n} = {getattr(ST, n)}")
print("SwizzleType members:")
for n in dir(SW):
    if not n.startswith("_"):
        try:
            print(f"   {n} = {getattr(SW, n).value}")
        except Exception:
            print(f"   {n} = {getattr(SW, n)}")
print()


def graph_us(body, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(4):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / iters * 1e3)
    del g
    return best


M, N, K = 2048, 4096, 4096
a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=2)
with torch.no_grad():
    gold = ref_impl.Model().cuda().eval()(a, sa, b, sb).float()
kb = K // 128
nb = N // 128
bt = b.t()
flops = 2.0 * M * N * K

B1x128 = ST.BlockWise1x128.value
B128 = ST.BlockWise128x128.value
NOSW = SW.NO_SWIZZLE.value

# candidate layouts for scale_a (logical (M,kb) 1x128 groups)
sa_row = sa                                  # (M,kb) row-major (native)
sa_col = sa.t().contiguous().t()             # (M,kb) col-major
sa_colT = sa.t().contiguous()                # (kb,M) row-major (same storage as sa_col)
# candidate layouts for scale_b (logical (nb,kb) 128x128 blocks)
sb_row = sb                                  # (nb,kb) row-major (native)
sb_t_row = sb.t().contiguous()               # (kb,nb) row-major
sb_col = sb.t().contiguous().t()             # (nb,kb) col-major
sb_tview = sb.t()                            # (kb,nb) col-major view

SA = {"sa_row(M,kb)": sa_row, "sa_col(M,kb)": sa_col, "sa_T(kb,M)row": sa_colT}
SB = {
    "sb_row(nb,kb)": sb_row,
    "sb_T(kb,nb)row": sb_t_row,
    "sb_col(nb,kb)": sb_col,
    "sb_Tview(kb,nb)col": sb_tview,
}

print("=" * 104)
print(f"_scaled_mm_v2 layout sweep  M={M} N={N} K={K}")
print("=" * 104)
ok_combos = []
for (an, av), (bn, bv), fa in itertools.product(SA.items(), SB.items(), (False, True)):
    try:
        o = torch._scaled_mm_v2(
            a, bt, [av], [B1x128], [NOSW], [bv], [B128], [NOSW], None, BF16, [], fa
        )
        r = float(((o.float() - gold).norm() / gold.norm()).item())
        tag = "GOOD" if r < 0.01 else "WRONG"
        print(f"  {an:<16} {bn:<20} fa={int(fa)}  rel={r:.5f}  {tag}")
        if r < 0.01:
            ok_combos.append((an, av, bn, bv, fa))
    except Exception as e:
        msg = str(e).replace("\n", " ")[:62]
        print(f"  {an:<16} {bn:<20} fa={int(fa)}  ERR {type(e).__name__}: {msg}")
print()

print("=" * 104)
print("timing of correct v2 combos (cuda graph) vs v1 baseline")
print("=" * 104)
ws = torch.empty((kb, M), device="cuda", dtype=torch.float32)
ws.copy_(sa.t())
base = graph_us(lambda: torch._scaled_mm(a, bt, scale_a=ws.t(), scale_b=sb.t(), out_dtype=BF16))
print(f"  v1 gemm-only                                    {base:8.2f} us {flops/(base*1e6):8.1f} TF")
basec = graph_us(
    lambda: (ws.copy_(sa.t()), torch._scaled_mm(a, bt, scale_a=ws.t(), scale_b=sb.t(), out_dtype=BF16))[1]
)
print(f"  v1 copy+gemm                                    {basec:8.2f} us {flops/(basec*1e6):8.1f} TF")
for an, av, bn, bv, fa in ok_combos:
    us = graph_us(
        lambda av=av, bv=bv, fa=fa: torch._scaled_mm_v2(
            a, bt, [av], [B1x128], [NOSW], [bv], [B128], [NOSW], None, BF16, [], fa
        )
    )
    print(f"  v2 {an:<16} {bn:<20} fa={int(fa)}  {us:8.2f} us {flops/(us*1e6):8.1f} TF")
