"""Correctness + config sweep for the v2 fused pipeline."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch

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
    ref = ref_impl.Model().cuda().eval()
    shapes = [(2, 4, 256, 64, 1), (2, 8, 300, 128, 2), (4, 16, 1024, 128, 3),
              (1, 1, 1, 64, 5), (1, 2, 65, 128, 7), (2, 3, 127, 128, 8), (3, 5, 511, 128, 10)]
    with torch.no_grad():
        print("=== correctness (C=64, BV=64) ===")
        for B, H, T, D, seed in shapes:
            inp = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=seed)
            o_ref = ref(*inp)
            o_new = k2.gated_delta_rule_v2(*inp, C=64)
            d = (o_new.float() - o_ref.float()).abs()
            ma, mr = float(d.max()), float((d / (o_ref.float().abs() + 1e-3)).mean())
            print(f"  ({B},{H},{T},{D}) max_abs={ma:.5f} mean_rel={mr:.5f} "
                  f"ok={bool(torch.isfinite(o_new).all()) and ma<=2.5e-2 and mr<=2e-2}")

        inp = ref_impl.get_inputs(B=4, H=16, T=1024, D=128, seed=42)
        print("=== end-to-end sweep (T=1024, D=128) ===")
        res = []
        for C, BV, nw2, ns2 in itertools.product((64, 128), (64, 128), (4, 8), (2, 3)):
            us, err = t_us(lambda: k2.gated_delta_rule_v2(*inp, C=C, BV=BV, nw2=nw2, ns2=ns2))
            if err:
                continue
            res.append((us, C, BV, nw2, ns2))
        res.sort()
        for us, C, BV, nw2, ns2 in res[:14]:
            print(f"  {us:7.1f} us  C={C:3d} BV={BV:3d} warps2={nw2} stages2={ns2}"
                  f"   ({157.52*1000/us:.0f}x)")


if __name__ == "__main__":
    main()
