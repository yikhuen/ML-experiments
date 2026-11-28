"""Sweep the v2 TMA / warp-specialized / split-K kernels over all 4 bench shapes."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kern_triton_v2 as v2  # noqa: E402
import ref_impl  # noqa: E402


def bench_ms(fn, iters=40):
    for _ in range(8):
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


SHAPES = [
    (512, 4096, 4096, 1),
    (2048, 4096, 4096, 2),
    (4096, 4096, 4096, 3),
    (1024, 7168, 4096, 4),
]

# (bm, bn, stages, warps)
TILES = [
    (64, 128, 4, 4),
    (64, 256, 4, 8),
    (128, 128, 3, 8),
    (128, 128, 4, 8),
    (128, 128, 6, 8),
    (128, 256, 3, 8),
    (128, 256, 4, 8),
    (256, 128, 3, 8),
    (64, 512, 3, 8),
    (128, 512, 2, 8),
]

ref = ref_impl.Model().cuda().eval()
print(f"{'shape':>16} {'kernel':>12} {'bm':>4} {'bn':>4} {'st':>3} {'w':>2} {'ws':>3} {'sk':>3} "
      f"{'ms':>9} {'TFLOPS':>8} {'rel':>9} ok")
print("-" * 100)

with torch.no_grad():
    for M, N, K, seed in SHAPES:
        a, sa, b, sb = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
        out_ref = ref(a, sa, b, sb).float()
        flops = 2.0 * M * N * K
        results = []

        variants = []
        for (bm, bn, st, w), ws in itertools.product(TILES, (False, True)):
            variants.append(("tma", bm, bn, st, w, ws, 1))
            variants.append(("tma_persist", bm, bn, st, w, ws, 1))
        for (bm, bn, st, w), sk in itertools.product(TILES, (2, 4)):
            variants.append(("tma_splitk", bm, bn, st, w, False, sk))

        for kind, bm, bn, st, w, ws, sk in variants:
            try:
                if kind == "tma":
                    fn = lambda: v2.gemm_tma(a, sa, b, sb, bm, bn, st, w, ws=ws)  # noqa: E731
                elif kind == "tma_persist":
                    fn = lambda: v2.gemm_tma_persistent(a, sa, b, sb, bm, bn, st, w, ws=ws)  # noqa: E731
                else:
                    fn = lambda: v2.gemm_tma_splitk(a, sa, b, sb, bm, bn, st, w, split_k=sk)  # noqa: E731
                o = fn()
                rel = float(((o.float() - out_ref).norm() / out_ref.norm()).item())
                cos = float(torch.nn.functional.cosine_similarity(
                    o.float().flatten(), out_ref.flatten(), dim=0).item())
                ok = bool(torch.isfinite(o).all().item() and rel <= 0.015 and cos >= 0.9998)
                ms = bench_ms(fn)
                results.append((ms, kind, bm, bn, st, w, ws, sk, rel, ok))
                print(f"{f'{M}x{N}x{K}':>16} {kind:>12} {bm:>4} {bn:>4} {st:>3} {w:>2} "
                      f"{str(ws):>3} {sk:>3} {ms:9.4f} {flops / (ms * 1e9):8.1f} {rel:9.5f} "
                      f"{'OK' if ok else 'BAD'}")
            except Exception as ex:
                msg = str(ex).replace("\n", " ")[:70]
                print(f"{f'{M}x{N}x{K}':>16} {kind:>12} {bm:>4} {bn:>4} {st:>3} {w:>2} "
                      f"{str(ws):>3} {sk:>3}      ERR {type(ex).__name__}: {msg}")

        ok_res = [r for r in results if r[9]]
        ok_res.sort()
        print(f"\n  >>> TOP5 for {M}x{N}x{K}:")
        for r in ok_res[:5]:
            print(f"      {r[1]:>12} bm={r[2]} bn={r[3]} st={r[4]} w={r[5]} ws={r[6]} sk={r[7]} "
                  f"-> {r[0]:.4f} ms  {flops / (r[0] * 1e9):.1f} TFLOPS")
        print()
        del a, sa, b, sb, out_ref
        torch.cuda.empty_cache()
