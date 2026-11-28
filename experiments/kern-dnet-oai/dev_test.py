"""Dev harness: correctness on many shapes + timing sweep. Not used by bench_eval."""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new
import ref_impl


def bench_ms(fn, inputs, warmup=10, iters=50):
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*inputs)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(statistics.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="64")
    ap.add_argument("--nb", default="")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    ref = ref_impl.Model().cuda().eval()
    shapes = [
        (2, 4, 256, 64, 1),
        (2, 8, 300, 128, 2),
        (4, 16, 1024, 128, 3),
    ]
    if args.full:
        shapes += [
            (1, 1, 1, 64, 5),
            (1, 2, 63, 64, 6),
            (1, 2, 65, 128, 7),
            (2, 3, 127, 128, 8),
            (1, 1, 129, 64, 9),
            (3, 5, 511, 128, 10),
        ]

    worst = 0.0
    with torch.no_grad():
        for cs in [int(x) for x in args.chunks.split(",")]:
            cand = kernel_new.ModelNew(chunk_size=cs).cuda().eval()
            print(f"\n===== chunk_size={cs} =====")
            ok_all = True
            for B, H, T, D, seed in shapes:
                inp = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=seed)
                o_ref = ref(*inp)
                o_new = cand(*inp)
                d = (o_new.float() - o_ref.float()).abs()
                ma = float(d.max())
                mr = float((d / (o_ref.float().abs() + 1e-3)).mean())
                ok = bool(torch.isfinite(o_new).all()) and ma <= 2.5e-2 and mr <= 2e-2
                ok_all &= ok
                worst = max(worst, ma)
                print(f"  ({B},{H},{T},{D}) max_abs={ma:.5f} mean_rel={mr:.5f} "
                      f"|o|max={float(o_ref.float().abs().max()):.3f} ok={ok}")
            inp = ref_impl.get_inputs(B=4, H=16, T=1024, D=128, seed=42)
            ms = bench_ms(cand, inp)
            print(f"  bench T=1024: {ms:.4f} ms   speedup_vs_157.52 = {157.52/ms:.1f}x   all_ok={ok_all}")


if __name__ == "__main__":
    main()
