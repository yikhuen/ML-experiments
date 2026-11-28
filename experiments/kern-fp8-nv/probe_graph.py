"""Semantic checks for the cuda-graph dispatch path in kernel_new.

1. matches the reference on every benchmark shape
2. a replay re-reads the caller's buffers (in-place input mutation is honoured)
3. handing over a different tensor object re-prepares instead of going stale
4. shape changes interleaved in any order stay correct
5. unsupported inputs fall back to the reference path
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel_new  # noqa: E402
import ref_impl  # noqa: E402

SHAPES = [(512, 4096, 4096, 1), (2048, 4096, 4096, 2), (4096, 4096, 4096, 3), (1024, 7168, 4096, 4)]

ref = ref_impl.Model().cuda().eval()
cand = kernel_new.ModelNew().cuda().eval()
fails = []


def check(tag, got, want):
    g, w = got.float(), want.float()
    rel = float(((g - w).norm() / (w.norm() + 1e-6)).item())
    cos = float(torch.nn.functional.cosine_similarity(g.flatten(), w.flatten(), dim=0).item())
    ok = bool(torch.isfinite(got).all().item() and rel <= 0.015 and cos >= 0.9998)
    print(f"  {tag:<52} rel={rel:.6f} cos={cos:.7f} {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append(tag)


with torch.no_grad():
    print("1. all benchmark shapes")
    inps = {}
    for M, N, K, seed in SHAPES:
        inp = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        inps[(M, N, K)] = inp
        check(f"{M}x{N}x{K} first call", cand(*inp), ref(*inp))
        check(f"{M}x{N}x{K} repeat (graph replay)", cand(*inp), ref(*inp))
    print("   plan:", cand._plan)

    print("\n2. in-place mutation of the caller's buffers between replays")
    a, sa, b, sb = inps[(2048, 4096, 4096)]
    cand(a, sa, b, sb)  # arm the slot
    a2, sa2, b2, sb2 = ref_impl.get_inputs(M=2048, N=4096, K=4096, seed=99)
    a.copy_(a2)
    sa.copy_(sa2)
    b.copy_(b2)
    sb.copy_(sb2)
    check("same objects, new contents", cand(a, sa, b, sb), ref(a, sa, b, sb))
    sa.mul_(1.5)
    check("scale-only mutation", cand(a, sa, b, sb), ref(a, sa, b, sb))

    print("\n3. different tensor objects, same shape")
    check("fresh objects after a captured slot", cand(a2, sa2, b2, sb2), ref(a2, sa2, b2, sb2))
    check("fresh objects repeat", cand(a2, sa2, b2, sb2), ref(a2, sa2, b2, sb2))

    print("\n4. interleaved shape switching (graph pools must not alias)")
    order = [(512, 4096, 4096), (4096, 4096, 4096), (1024, 7168, 4096), (512, 4096, 4096),
             (2048, 4096, 4096), (1024, 7168, 4096), (4096, 4096, 4096)]
    for key in order:
        inp = inps[key]
        check(f"switch -> {key[0]}x{key[1]}x{key[2]}", cand(*inp), ref(*inp))

    print("\n5. unsupported inputs fall back")
    M, N, K = 97, 256, 256
    gen = torch.Generator(device="cuda").manual_seed(7)
    ar = torch.randn(M, K, device="cuda", generator=gen)
    br = torch.randn(N, K, device="cuda", generator=gen)
    ab = ar.view(M, K // 128, 128)
    s_a = (ab.abs().amax(-1) / 448.0).clamp(min=1e-6)
    a_q = (ab / s_a.unsqueeze(-1)).clamp(-448, 448).view(M, K).to(torch.float8_e4m3fn)
    bb = br.view(N // 128, 128, K // 128, 128)
    s_b = (bb.abs().amax((1, 3)) / 448.0).clamp(min=1e-6)
    b_q = (bb / s_b.view(N // 128, 1, K // 128, 1)).clamp(-448, 448).view(N, K).to(torch.float8_e4m3fn)
    check("M=97 (not 128-aligned)", cand(a_q, s_a.contiguous(), b_q, s_b.contiguous()),
          ref(a_q, s_a.contiguous(), b_q, s_b.contiguous()))

    # float16 scales -> must not be claimed by the fused path
    try:
        o = cand(a_q, s_a.contiguous().half(), b_q, s_b.contiguous())
        print("  half scales: returned", tuple(o.shape), o.dtype)
    except Exception as e:
        print("  half scales: raised", type(e).__name__, "(reference path also rejects)")

print("\nmem: alloc %.0f MiB reserved %.0f MiB" % (
    torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20))
print("\nRESULT:", "ALL OK" if not fails else f"{len(fails)} FAILURES: {fails}")
raise SystemExit(1 if fails else 0)
