"""Per-kernel timing breakdown for the chunked WY pipeline."""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new as kn
import ref_impl


def t_ms(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    B, H, T, D = 4, 16, 1024, 128
    q, k, v, g, beta = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=42)
    BH = B * H
    C = 64
    NC = triton.cdiv(T, C)
    BV = min(D, 64)
    NV = D // BV
    qf = q.view(BH, T, D)
    kf = k.view(BH, T, D)
    vf = v.view(BH, T, D)
    gf = g.view(BH, T).float()
    bf = beta.view(BH, T).float()
    dev = q.device
    w = torch.empty((BH, T, D), device=dev, dtype=q.dtype)
    ub = torch.empty((BH, T, D), device=dev, dtype=torch.float32)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    u = torch.empty((BH, T, D), device=dev, dtype=q.dtype)
    h = torch.empty((BH, NC, D, D), device=dev, dtype=q.dtype)
    o = torch.empty((BH, T, D), device=dev, dtype=q.dtype)

    nb = kn._nb_for(C)
    f1 = lambda: kn._wy_prepare[(NC, BH)](kf, vf, gf, bf, w, ub, a, T, D=D, C=C, NB=nb,
                                          num_warps=4, num_stages=2)
    f2 = lambda: kn._state_scan[(NV, BH)](w, ub, kf, a, u, h, T, NC, D=D, C=C, BV=BV,
                                          num_warps=4, num_stages=2)
    f3 = lambda: kn._chunk_output[(NC, NV, BH)](qf, kf, u, h, a, o, T, NC, D=D, C=C, BV=BV,
                                                num_warps=4, num_stages=2)
    t1, t2, t3 = t_ms(f1), t_ms(f2), t_ms(f3)
    tot = t_ms(lambda: kn.gated_delta_rule(q, k, v, g, beta, C=C))
    empty = t_ms(lambda: None, warmup=5, iters=30)
    print(f"  prepare : {t1*1000:7.1f} us   (grid {NC*BH})")
    print(f"  scan    : {t2*1000:7.1f} us   (grid {NV*BH})")
    print(f"  output  : {t3*1000:7.1f} us   (grid {NC*NV*BH})")
    print(f"  sum     : {(t1+t2+t3)*1000:7.1f} us")
    print(f"  end2end : {tot*1000:7.1f} us   (launch/alloc overhead "
          f"{(tot-t1-t2-t3)*1000:.1f} us, empty-loop {empty*1000:.1f} us)")


if __name__ == "__main__":
    main()
