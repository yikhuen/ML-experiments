"""Development harness: correctness + latency sweep across candidate implementations.

Not part of the graded path (bench_eval.py is). Used to pick the winning kernel
and autotune configuration per shape.

Usage:
    python experiments/kern-fp8-nv/dev_bench.py [impl ...]
"""
from __future__ import annotations

import statistics
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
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
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*inputs)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(statistics.median(times))


# --------------------------------------------------------------------------- #
# candidate implementations
# --------------------------------------------------------------------------- #
def make_impls():
    impls = {}

    import kern_triton

    impls["triton"] = kern_triton.gemm
    impls["triton_persist"] = kern_triton.gemm_persistent

    def _colmajor(t):
        return t.t().contiguous().t()

    def scaled_mm(a, sa, b, sb):
        # torch._scaled_mm blockwise contract (probed on torch 2.15):
        #   scale_a : (M, K//128)      column-major ("outer-dim-major")
        #   scale_b : (K//128, N//128) column-major
        return torch._scaled_mm(
            a,
            b.t(),
            scale_a=_colmajor(sa),
            scale_b=_colmajor(sb.t().contiguous()),
            out_dtype=torch.bfloat16,
        )

    impls["scaled_mm"] = scaled_mm

    try:
        import kern_triton_tma

        impls["triton_tma"] = kern_triton_tma.gemm
    except Exception:
        pass

    return impls


def main():
    want = sys.argv[1:]
    impls = make_impls()
    if want:
        impls = {k: v for k, v in impls.items() if k in want}
    ref = ref_impl.Model().cuda().eval()

    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
    hdr = f"{'shape':>22} {'impl':>16} {'ms':>9} {'TFLOPS':>9} {'rel_l2':>10} {'cos':>11} ok"
    print(hdr)
    print("-" * len(hdr))

    totals = {}
    with torch.no_grad():
        for M, N, K, seed in SHAPES:
            inp = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
            out_ref = ref(*inp)
            r_ms = bench_ms(ref, inp, 6, 25)
            flops = 2.0 * M * N * K
            totals.setdefault("ref", 0.0)
            totals["ref"] += r_ms
            print(
                f"{f'{M}x{N}x{K}':>22} {'ref':>16} {r_ms:9.4f} {flops / (r_ms * 1e9):9.1f} "
                f"{0.0:10.6f} {1.0:11.7f} -"
            )
            for name, fn in impls.items():
                try:
                    out = fn(*inp)
                    assert out.shape == out_ref.shape, (out.shape, out_ref.shape)
                    assert out.dtype == out_ref.dtype, (out.dtype, out_ref.dtype)
                    r_f, c_f = out_ref.float(), out.float()
                    rel = float(((c_f - r_f).norm() / (r_f.norm() + 1e-6)).item())
                    cos = float(
                        torch.nn.functional.cosine_similarity(
                            c_f.flatten(), r_f.flatten(), dim=0
                        ).item()
                    )
                    ok = bool(torch.isfinite(out).all().item() and rel <= 0.015 and cos >= 0.9998)
                    ms = bench_ms(fn, inp)
                    totals.setdefault(name, 0.0)
                    totals[name] += ms
                    print(
                        f"{'':>22} {name:>16} {ms:9.4f} {flops / (ms * 1e9):9.1f} "
                        f"{rel:10.6f} {cos:11.7f} {'OK' if ok else 'FAIL'}"
                    )
                except Exception as e:
                    totals[name] = float("inf")
                    print(f"{'':>22} {name:>16} {'ERR':>9}  {type(e).__name__}: {str(e)[:110]}")
                    if "-v" in sys.argv:
                        traceback.print_exc()
            del inp, out_ref
            torch.cuda.empty_cache()

    print("\n=== totals (ms over 4 shapes) ===")
    ref_tot = totals.pop("ref")
    print(f"{'ref':>16} {ref_tot:9.4f}  speedup 1.00x")
    for name, t in sorted(totals.items(), key=lambda kv: kv[1]):
        print(f"{name:>16} {t:9.4f}  speedup {ref_tot / max(t, 1e-9):6.2f}x")

    # report chosen autotune configs
    try:
        import kern_triton

        for kname, k in (("tiled", kern_triton._kb_fp8_gemm),
                         ("persist", kern_triton._kb_fp8_gemm_persistent)):
            if getattr(k, "cache", None):
                print(f"\n--- best configs [{kname}] ---")
                for cache in k.cache.values() if isinstance(k.cache, dict) else []:
                    pass
                for key, cfg in list(k.cache.items()):
                    print("  ", key, "->", cfg)
    except Exception:
        pass


if __name__ == "__main__":
    main()
