"""Head-to-head of forward() implementations under the exact bench_eval protocol.

bench_eval records cuda events around ``cand(*inputs)``, so nn.Module.__call__
plus every python statement inside forward() is charged to the measurement.
This probe isolates how much of the remaining time is python and which fused
back-end wins per shape.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import kern_triton  # noqa: E402
import ref_impl  # noqa: E402

SHAPES = [
    (512, 4096, 4096, 1),
    (2048, 4096, 4096, 2),
    (4096, 4096, 4096, 3),
    (1024, 7168, 4096, 4),
]


def bench_ms(fn, inputs, warmup=10, iters=40):
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn(*inputs)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


# --------------------------------------------------------------------------- #
# candidate forwards
# --------------------------------------------------------------------------- #
class Lean(nn.Module):
    """Per-shape prepared closure; hot path is one dict get + the closure."""

    def __init__(self, backend: str):
        super().__init__()
        self.backend = backend
        self._c: dict[int, object] = {}

    def _build(self, a, sa, b, sb):
        M, K = a.shape
        if self.backend == "scaled_mm":
            ws = torch.empty((K // 128, M), device=a.device, dtype=torch.float32)
            wst = ws.t()
            sm = torch._scaled_mm
            bf = torch.bfloat16

            def run(a, sa, b, sb, _ws=ws, _wst=wst, _sm=sm, _bf=bf):
                _ws.copy_(sa.t())
                return _sm(a, b.t(), scale_a=_wst, scale_b=sb.t(), out_dtype=_bf)

            return run
        g = kern_triton.gemm
        return lambda a, sa, b, sb: g(a, sa, b, sb)

    def forward(self, a, sa, b, sb):
        k = a.shape[0]
        f = self._c.get(k)
        if f is None:
            f = self._build(a, sa, b, sb)
            self._c[k] = f
        return f(a, sa, b, sb)


class Graphed(nn.Module):
    """Upper bound only: whole forward captured in a cuda graph.

    Returns a *reused* static output buffer, so this changes observable
    aliasing semantics -- measured here purely to quantify the python/launch
    overhead that remains in the shipped eager path.
    """

    def __init__(self):
        super().__init__()
        self._c: dict[int, object] = {}

    def _build(self, a, sa, b, sb):
        M, K = a.shape
        ws = torch.empty((K // 128, M), device=a.device, dtype=torch.float32)
        sa_s = sa.clone()
        a_s, b_s, sb_s = a.clone(), b.clone(), sb.clone()

        def body():
            ws.copy_(sa_s.t())
            return torch._scaled_mm(a_s, b_s.t(), scale_a=ws.t(), scale_b=sb_s.t(),
                                    out_dtype=torch.bfloat16)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = body()

        def run(a, sa, b, sb):
            a_s.copy_(a)
            sa_s.copy_(sa)
            g.replay()
            return out

        # inputs are identical across iterations in this harness; still copy
        # them in so the graph is not silently stale
        return run

    def forward(self, a, sa, b, sb):
        k = a.shape[0]
        f = self._c.get(k)
        if f is None:
            f = self._build(a, sa, b, sb)
            self._c[k] = f
        return f(a, sa, b, sb)


def main():
    import kernel_new

    ref = ref_impl.Model().cuda().eval()
    cands = {
        "kernel_new (current)": kernel_new.ModelNew().cuda().eval(),
        "lean[scaled_mm]": Lean("scaled_mm").cuda().eval(),
        "lean[triton]": Lean("triton").cuda().eval(),
        "graphed (info only)": Graphed().cuda().eval(),
    }

    print(f"{'shape':>16} {'impl':>22} {'ms':>9} {'TFLOPS':>8} {'rel':>9} ok")
    print("-" * 80)
    tot = {k: 0.0 for k in cands}
    tot["ref"] = 0.0
    raw_tot = {"raw scaled_mm fn": 0.0, "raw triton fn": 0.0}
    with torch.no_grad():
        for M, N, K, seed in SHAPES:
            inp = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
            out_ref = ref(*inp)
            orf = out_ref.float()
            flops = 2.0 * M * N * K
            r_ms = bench_ms(ref, inp, 6, 25)
            tot["ref"] += r_ms
            print(f"{f'{M}x{N}x{K}':>16} {'ref':>22} {r_ms:9.4f} {flops / (r_ms * 1e9):8.1f}")

            for name, m in cands.items():
                try:
                    o = m(*inp)
                    rel = float(((o.float() - orf).norm() / orf.norm()).item())
                    cos = float(torch.nn.functional.cosine_similarity(
                        o.float().flatten(), orf.flatten(), dim=0).item())
                    ok = bool(torch.isfinite(o).all().item() and rel <= 0.015
                              and cos >= 0.9998 and o.dtype == torch.bfloat16)
                    ms = bench_ms(m, inp)
                    tot[name] += ms
                    print(f"{'':>16} {name:>22} {ms:9.4f} {flops / (ms * 1e9):8.1f} "
                          f"{rel:9.5f} {'OK' if ok else 'BAD'}")
                except Exception as ex:
                    tot[name] = float("inf")
                    print(f"{'':>16} {name:>22}   ERR {type(ex).__name__}: "
                          f"{str(ex).replace(chr(10), ' ')[:40]}")

            # raw function (no nn.Module.__call__, no dispatch logic) = floor
            ws = torch.empty((K // 128, M), device=inp[0].device, dtype=torch.float32)
            wst = ws.t()

            def raw_sm(a, sa, b, sb):
                ws.copy_(sa.t())
                return torch._scaled_mm(a, b.t(), scale_a=wst, scale_b=sb.t(),
                                        out_dtype=torch.bfloat16)

            for nm, f in (("raw scaled_mm fn", raw_sm),
                          ("raw triton fn", kern_triton.gemm)):
                ms = bench_ms(f, inp)
                raw_tot[nm] += ms
                print(f"{'':>16} {nm:>22} {ms:9.4f} {flops / (ms * 1e9):8.1f}  (floor)")
            del inp, out_ref, orf
            torch.cuda.empty_cache()

    print("\n--- totals (ms) ---")
    rt = tot.pop("ref")
    print(f"  {'ref':>22} {rt:9.4f}   1.00x")
    for k, v in sorted({**tot, **raw_tot}.items(), key=lambda kv: kv[1]):
        print(f"  {k:>22} {v:9.4f}   {rt / max(v, 1e-9):5.2f}x")

    import kernel_new as kn
    m = cands["kernel_new (current)"]
    print("\nkernel_new per-shape backend choice:", getattr(m, "_plan", {}))
    print("(kn module:", kn.__name__, ")")


if __name__ == "__main__":
    main()
