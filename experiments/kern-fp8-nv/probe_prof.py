"""Where do the remaining microseconds go?

Splits the harness-style per-call measurement into
  (a) pure GPU kernel time       (amortized over a long loop, one sync)
  (b) CPU dispatch overhead      (per-call event timing minus (a))
  (c) scale-relayout copy cost
and tries CUDA-graph replay as an overhead killer.
"""

from __future__ import annotations

import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl  # noqa: E402

BF16 = torch.bfloat16
SHAPES = [(512, 4096, 4096, 1), (2048, 4096, 4096, 2), (4096, 4096, 4096, 3), (1024, 7168, 4096, 4)]


def per_call_ms(fn, iters=40, warmup=10):
    """Exactly what bench_eval does: event pair around each single call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def loop_ms(fn, iters=100, warmup=20):
    """Amortized: many launches between two events -> hides CPU dispatch."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / iters)
    return best


def cpu_ms(fn, iters=50):
    import time

    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) * 1e3 / iters


def main():
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    print("SMs:", torch.cuda.get_device_properties(0).multi_processor_count)
    print()

    for M, N, K in [(s[0], s[1], s[2]) for s in SHAPES]:
        seed = dict((s[:3], s[3]) for s in SHAPES)[(M, N, K)]
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        kb = K // 128
        flops = 2.0 * M * N * K

        ws = torch.empty((kb, M), device="cuda", dtype=torch.float32)
        sa_t, ws_t, sb_t, bt = sa.t(), ws.t(), sb.t(), b.t()

        def gemm_only():
            return torch._scaled_mm(a, bt, scale_a=ws_t, scale_b=sb_t, out_dtype=BF16)

        def copy_only():
            ws.copy_(sa_t)

        def both():
            ws.copy_(sa_t)
            return torch._scaled_mm(a, bt, scale_a=ws_t, scale_b=sb_t, out_dtype=BF16)

        ws.copy_(sa_t)
        out = gemm_only()

        # pre-allocated out variant (kills the caching-allocator call)
        out_buf = torch.empty((M, N), device="cuda", dtype=BF16)

        def both_out():
            ws.copy_(sa_t)
            return torch._scaled_mm(a, bt, scale_a=ws_t, scale_b=sb_t, out_dtype=BF16, out=out_buf)

        have_out = True
        try:
            both_out()
        except Exception as ex:
            have_out = False
            print("  (no out= support:", type(ex).__name__, str(ex)[:60], ")")

        # cuda graph
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                both()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph_ok = True
        try:
            with torch.cuda.graph(g):
                g_out = both()
        except Exception as ex:
            graph_ok = False
            print("  graph capture failed:", type(ex).__name__, str(ex)[:80])

        def replay():
            g.replay()

        print(f"=== M={M} N={N} K={K}  ({flops/1e9:.1f} GFLOP) ===")
        rows = [
            ("gemm only   per-call", per_call_ms(gemm_only)),
            ("gemm only   loop    ", loop_ms(gemm_only)),
            ("copy only   per-call", per_call_ms(copy_only)),
            ("copy only   loop    ", loop_ms(copy_only)),
            ("copy+gemm   per-call", per_call_ms(both)),
            ("copy+gemm   loop    ", loop_ms(both)),
        ]
        if have_out:
            rows += [
                ("copy+gemm/out per-call", per_call_ms(both_out)),
                ("copy+gemm/out loop    ", loop_ms(both_out)),
            ]
        if graph_ok:
            rows += [
                ("cudagraph   per-call", per_call_ms(replay)),
                ("cudagraph   loop    ", loop_ms(replay)),
            ]
        for name, ms in rows:
            tf = flops / (ms * 1e9)
            print(f"  {name}: {ms*1e3:8.2f} us   {tf:7.1f} TFLOPS")
        print(f"  cpu-time copy+gemm : {cpu_ms(both)*1e3:8.2f} us")
        if graph_ok:
            print(f"  cpu-time replay    : {cpu_ms(replay)*1e3:8.2f} us")
        print()
        del g
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
