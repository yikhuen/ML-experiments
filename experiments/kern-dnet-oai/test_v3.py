"""Correctness + per-kernel sweep for v3, incl. register/spill report."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_v3 as k3
import ref_impl


def t_us(fn, warmup=20, iters=60):
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
    except Exception as e:
        return None, repr(e)[:110]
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
    ref = ref_impl.Model().cuda().eval()
    shapes = [(2, 4, 256, 64, 1), (2, 8, 300, 128, 2), (4, 16, 1024, 128, 3),
              (1, 1, 1, 64, 5), (1, 2, 65, 128, 7), (3, 5, 511, 128, 10)]
    with torch.no_grad():
        print("=== correctness: NB sweep (accuracy of the blocked inverse) ===")
        for nb in (1, 4, 16, 64):
            worst_a = worst_r = 0.0
            for B, H, T, D, seed in shapes:
                inp = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=seed)
                o_ref = ref(*inp)
                o_new = k3.gated_delta_rule_v3(*inp, C=64, nb=nb)
                d = (o_new.float() - o_ref.float()).abs()
                worst_a = max(worst_a, float(d.max()))
                worst_r = max(worst_r, float((d / (o_ref.float().abs() + 1e-3)).mean()))
                assert torch.isfinite(o_new).all()
            print(f"  NB={nb:2d}: worst max_abs={worst_a:.5f} (tol 2.5e-2)  "
                  f"worst mean_rel={worst_r:.5f} (tol 2e-2)  "
                  f"{'PASS' if worst_a <= 2.5e-2 and worst_r <= 2e-2 else 'FAIL'}")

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

        print("=== _wy_inverse (C=64) ===")
        res = []
        for NB, nw, ns in itertools.product((8, 16, 32, 64), (4, 8), (1, 2, 3)):
            nlev = NB.bit_length() - 1
            ker = [None]

            def f(NB=NB, nlev=nlev, nw=nw, ns=ns, ker=ker):
                ker[0] = k3._wy_inverse[(NC, BH)](kf, gf, bf, x, a, T, NC, D=D, C=C, NB=NB,
                                                  NLEV=nlev, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            res.append((us, NB, nw, ns, ker[0].n_regs, ker[0].n_spills))
        res.sort()
        for us, NB, nw, ns, nr, sp in res[:8]:
            print(f"  {us:7.1f} us  NB={NB:2d} warps={nw} stages={ns}  regs={nr} spills={sp}")

        print("=== _scan_output (C=64) ===")
        res2 = []
        for BV, nw, ns in itertools.product((16, 32, 64), (2, 4, 8), (2, 3, 4)):
            NV = D // BV
            ker = [None]

            def f(BV=BV, NV=NV, nw=nw, ns=ns, ker=ker):
                ker[0] = k3._scan_output[(NV, BH)](qf, kf, vf, x, a, o, T, NC, D=D, C=C,
                                                   BV=BV, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            res2.append((us, BV, nw, ns, ker[0].n_regs, ker[0].n_spills))
        res2.sort()
        for us, BV, nw, ns, nr, sp in res2[:12]:
            print(f"  {us:7.1f} us  BV={BV:3d} warps={nw} stages={ns}  regs={nr} spills={sp}")

        print(f"\n  best {res[0][0]:.1f} + {res2[0][0]:.1f} = {res[0][0]+res2[0][0]:.1f} us")
        for cfg in [dict(C=64, nb=16, ns2=3), dict(C=64, nb=32, ns2=3), dict(C=64, nb=64, ns2=3)]:
            us, _ = t_us(lambda cfg=cfg: k3.gated_delta_rule_v3(q, k, v, g, beta, **cfg))
            print(f"  end-to-end {cfg}: {us:.1f} us  ({157.52*1000/us:.0f}x)")


if __name__ == "__main__":
    main()
