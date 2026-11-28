"""Per-kernel breakdown + prepare-kernel config sweep for the v2 pipeline."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_v2 as k2
import ref_impl


def t_us(fn, warmup=20, iters=60):
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
    except Exception as e:
        return None, repr(e)[:120]
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts) * 1000, None


def main():
    B, H, T, D = 4, 16, 1024, 128
    q, k, v, g, beta = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=42)
    BH, C = B * H, 64
    NC = triton.cdiv(T, C)
    qf, kf, vf = q.view(BH, T, D), k.view(BH, T, D), v.view(BH, T, D)
    gf, bf = g.view(BH, T).float(), beta.view(BH, T).float()
    dev = q.device
    x = torch.empty((BH, NC, C, C), device=dev, dtype=q.dtype)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    o = torch.empty((BH, T, D), device=dev, dtype=q.dtype)

    print("=== _wy_inverse sweep (C=64) ===")
    res = []
    for NB, hier, nw, ns in itertools.product((1, 2, 4, 8, 16), (True, False), (4, 8), (1, 2, 3)):
        if NB == 1 and not hier:
            continue
        nlev = (NB.bit_length() - 1) if hier else 0
        f = lambda NB=NB, nlev=nlev, nw=nw, ns=ns: k2._wy_inverse[(NC, BH)](
            kf, gf, bf, x, a, T, NC, D=D, C=C, NB=NB, NLEV=nlev, num_warps=nw, num_stages=ns)
        us, err = t_us(f)
        if err:
            print(f"  NB={NB} hier={hier} nw={nw} ns={ns}: {err}")
            continue
        res.append((us, NB, hier, nw, ns))
    res.sort()
    for us, NB, hier, nw, ns in res[:10]:
        print(f"  {us:7.1f} us  NB={NB:2d} hier={int(hier)} warps={nw} stages={ns}")

    print("=== _scan_output sweep (C=64, BV=64) ===")
    res2 = []
    for BV, nw, ns in itertools.product((64,), (4, 8), (1, 2, 3, 4)):
        NV = D // BV
        f = lambda BV=BV, NV=NV, nw=nw, ns=ns: k2._scan_output[(NV, BH)](
            qf, kf, vf, x, a, o, T, NC, D=D, C=C, BV=BV, num_warps=nw, num_stages=ns)
        us, err = t_us(f)
        if err:
            print(f"  BV={BV} nw={nw} ns={ns}: {err}")
            continue
        res2.append((us, BV, nw, ns))
    res2.sort()
    for us, BV, nw, ns in res2:
        print(f"  {us:7.1f} us  BV={BV} warps={nw} stages={ns}")

    best1, best2 = res[0][0], res2[0][0]
    print(f"\n  best prepare {best1:.1f} us + best scan {best2:.1f} us = {best1+best2:.1f} us")
    us, _ = t_us(lambda: k2.gated_delta_rule_v2(q, k, v, g, beta, C=64))
    print(f"  end-to-end (default cfg): {us:.1f} us")


if __name__ == "__main__":
    main()
