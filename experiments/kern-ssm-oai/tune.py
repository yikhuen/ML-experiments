"""Dev harness: correctness on all bench shapes + config sweep + per-kernel timing.

Not part of the graded path (bench_eval.py is). Usage:
    python experiments/kern-ssm-oai/tune.py [--sweep] [--shapes]
"""
from __future__ import annotations

import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new
import ref_impl

SHAPES = [(2, 128, 512, 16, 1), (4, 333, 512, 16, 2), (8, 1024, 512, 16, 3)]
BENCH = (8, 1024, 512, 16, 42)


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


def bench_graph_ms(fn, inputs, iters=200):
    """Pure GPU time: enqueue many iterations between two events."""
    for _ in range(5):
        fn(*inputs)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn(*inputs)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--shapes", action="store_true")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--parts", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    ref = ref_impl.Model(512, 16, 4).cuda().eval()
    cand = kernel_new.ModelNew(512, 16, 4).cuda().eval()
    cand.load_state_dict(ref.state_dict())

    with torch.no_grad():
        if args.shapes or not args.sweep:
            print("=== correctness ===")
            allok = True
            for B, L, D, N, seed in SHAPES:
                inp = ref_impl.get_inputs(B=B, L=L, D=D, N=N, seed=seed)
                o_ref = ref(*inp)
                o_new = cand(*inp)
                d = (o_new.float() - o_ref.float()).abs()
                ma = d.max().item()
                mr = (d / (o_ref.float().abs() + 1e-3)).mean().item()
                ok = bool(torch.isfinite(o_new).all()) and ma <= 2.5e-2 and mr <= 1.5e-2
                allok &= ok
                print(f"  B={B} L={L}: max_abs={ma:.5f} mean_rel={mr:.5f} "
                      f"dtype={o_new.dtype} {'OK' if ok else 'FAIL'}")
            print("  all_ok:", allok)

        B, L, D, N, seed = BENCH
        inp = ref_impl.get_inputs(B=B, L=L, D=D, N=N, seed=seed)

        if args.ref:
            rms = bench_ms(ref, inp, warmup=2, iters=6)
            print(f"=== ref: {rms:.4f} ms ===")

        if args.parts:
            print("=== per-kernel breakdown ===")
            for name, fn in kernel_new.part_fns(cand, inp):
                t = bench_graph_ms(fn, (), iters=100)
                print(f"  {name:<22s} {t*1000:8.2f} us")
            for k, v in kernel_new.KSTATS.items():
                print(f"  [stats] {k}: {v}")

        if args.sweep:
            print("=== sweep (bench shape) ===")
            results = []
            for BT, BD, nw, ns in itertools.product([4, 8, 16, 32], [16, 32], [2, 4, 8], [1, 2]):
                cand.cfg = dict(kernel_new.CFG, BT=BT, BD=BD, num_warps=nw, num_stages=ns)
                try:
                    o = cand(*inp)
                    torch.cuda.synchronize()
                    if not torch.isfinite(o).all():
                        raise RuntimeError("nonfinite")
                    t = bench_graph_ms(cand, inp, iters=100)
                except Exception as ex:
                    print(f"  BT={BT:3d} BD={BD:3d} w={nw} s={ns}: FAIL {type(ex).__name__} "
                          f"{str(ex)[:90]}")
                    continue
                results.append((t, BT, BD, nw, ns))
                print(f"  BT={BT:3d} BD={BD:3d} w={nw} s={ns}: {t*1000:8.2f} us")
            results.sort()
            print("  best:", [(f"{t*1000:.2f}us", f"BT={a} BD={b} w={c} s={d}")
                              for t, a, b, c, d in results[:6]])
            cand.cfg = dict(kernel_new.CFG)

        # timing breakdown with the final config
        t_full_ev = bench_ms(cand, inp, warmup=10, iters=50)
        t_full_gpu = bench_graph_ms(cand, inp, iters=200)
        print(f"=== bench shape: event-per-call {t_full_ev*1000:.2f} us | "
              f"pipelined {t_full_gpu*1000:.2f} us ===")
        print(f"    implied speedup vs 80.18 ms ref: {80.1756/t_full_ev:.0f}x "
              f"(pipelined {80.1756/t_full_gpu:.0f}x)")


if __name__ == "__main__":
    main()
