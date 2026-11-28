"""Config sweep for the three WY kernels: chunk size, sub-blocks, warps, stages."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new as kn
import ref_impl


def t_us(fn, warmup=20, iters=60):
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
    except Exception as e:
        return None, repr(e)[:90]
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
    BH = B * H
    qf, kf, vf = q.view(BH, T, D), k.view(BH, T, D), v.view(BH, T, D)
    gf, bf = g.view(BH, T).float(), beta.view(BH, T).float()
    dev = q.device
    w = torch.empty((BH, T, D), device=dev, dtype=q.dtype)
    ub32 = torch.empty((BH, T, D), device=dev, dtype=torch.float32)
    ub16 = torch.empty((BH, T, D), device=dev, dtype=q.dtype)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    u = torch.empty((BH, T, D), device=dev, dtype=q.dtype)
    o = torch.empty((BH, T, D), device=dev, dtype=q.dtype)

    print("=== prepare ===")
    best = {}
    for C in (32, 64, 128):
        NC = triton.cdiv(T, C)
        for NB, nw, ns, ubt in itertools.product((1, 2, 4, 8), (4, 8), (1, 2, 3), ("f32", "bf16")):
            if C // NB < 2:
                continue
            ub = ub32 if ubt == "f32" else ub16
            f = lambda C=C, NC=NC, NB=NB, nw=nw, ns=ns, ub=ub: kn._wy_prepare[(NC, BH)](
                kf, vf, gf, bf, w, ub, a, T, D=D, C=C, NB=NB, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            key = C
            if key not in best or us < best[key][0]:
                best[key] = (us, NB, nw, ns, ubt)
    for C, (us, NB, nw, ns, ubt) in sorted(best.items()):
        print(f"  C={C:3d}  best {us:7.1f} us  NB={NB} warps={nw} stages={ns} ub={ubt}")

    print("=== scan ===")
    best = {}
    for C in (32, 64, 128):
        NC = triton.cdiv(T, C)
        h = torch.empty((BH, NC, D, D), device=dev, dtype=q.dtype)
        for BV, nw, ns in itertools.product((32, 64, 128), (1, 2, 4, 8), (1, 2, 3)):
            if BV > D:
                continue
            NV = D // BV
            f = lambda C=C, NC=NC, BV=BV, NV=NV, nw=nw, ns=ns, h=h: kn._state_scan[(NV, BH)](
                w, ub32, kf, a, u, h, T, NC, D=D, C=C, BV=BV, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            if C not in best or us < best[C][0]:
                best[C] = (us, BV, nw, ns)
    for C, (us, BV, nw, ns) in sorted(best.items()):
        print(f"  C={C:3d}  best {us:7.1f} us  BV={BV} warps={nw} stages={ns}")

    print("=== output ===")
    best = {}
    for C in (32, 64, 128):
        NC = triton.cdiv(T, C)
        h = torch.empty((BH, NC, D, D), device=dev, dtype=q.dtype)
        for BV, nw, ns in itertools.product((32, 64, 128), (2, 4, 8), (1, 2, 3)):
            if BV > D:
                continue
            NV = D // BV
            f = lambda C=C, NC=NC, BV=BV, NV=NV, nw=nw, ns=ns, h=h: kn._chunk_output[(NC, NV, BH)](
                qf, kf, u, h, a, o, T, NC, D=D, C=C, BV=BV, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            if C not in best or us < best[C][0]:
                best[C] = (us, BV, nw, ns)
    for C, (us, BV, nw, ns) in sorted(best.items()):
        print(f"  C={C:3d}  best {us:7.1f} us  BV={BV} warps={nw} stages={ns}")


if __name__ == "__main__":
    main()
