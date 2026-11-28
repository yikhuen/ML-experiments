"""Dev harness: validate torch-chunked + Triton paths against ref_impl, and time them."""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new as K
import ref_impl


def err(a, b):
    d = (a.float() - b.float()).abs()
    return float(d.max()), float((d / (b.float().abs() + 1e-3)).mean())


def bench(fn, inp, warmup=5, iters=20):
    for _ in range(warmup):
        fn(*inp)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*inp)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    ref = ref_impl.Model().cuda().eval()
    shapes = [(2, 4, 256, 64, 1), (2, 8, 300, 128, 2), (4, 16, 1024, 128, 3)]
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    with torch.no_grad():
        for B, H, T, D, seed in shapes:
            inp = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=seed)
            o_ref = ref(*inp)
            line = f"[{B},{H},{T},{D}]"
            if which in ("all", "torch"):
                o_t = K.chunk_gated_delta_rule_torch(*inp)
                line += "  torch: ma=%.3e mr=%.3e" % err(o_t, o_ref)
            if which in ("all", "triton"):
                try:
                    o_k = K.chunk_gated_delta_rule(*inp)
                    ma, mr = err(o_k, o_ref)
                    line += "  triton: ma=%.3e mr=%.3e fin=%s" % (
                        ma, mr, bool(torch.isfinite(o_k).all()))
                except Exception as exc:  # noqa: BLE001
                    line += f"  triton: FAIL {type(exc).__name__}: {exc}"
            print(line, flush=True)

        inp = ref_impl.get_inputs(B=4, H=16, T=1024, D=128, seed=42)
        t0 = time.time()
        ms = bench(lambda *a: K.chunk_gated_delta_rule(*a), inp)
        print(f"triton B4H16T1024D128: {ms:.4f} ms   speedup vs 145.26ms = {145.26/ms:.1f}x"
              f"   (bench wall {time.time()-t0:.1f}s)", flush=True)
        print("cfg:", K.CFG, flush=True)


if __name__ == "__main__":
    main()
