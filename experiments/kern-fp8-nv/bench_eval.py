"""READ-ONLY Correctness & H100 Benchmark Harness for 128x128 Block-Scaled FP8 GEMM.
DO NOT MODIFY THIS FILE.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new
import ref_impl


def bench_ms(fn, inputs, warmup: int = 10, iters: int = 40) -> float:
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


def main() -> None:
    ref = ref_impl.Model().cuda().eval()
    cand = kernel_new.ModelNew().cuda().eval()

    shapes = [
        (512, 4096, 4096, 1),
        (2048, 4096, 4096, 2),
        (4096, 4096, 4096, 3),
        (1024, 7168, 4096, 4),
    ]
    all_ok = True
    max_cos_err = 0.0
    max_rel = 0.0
    ref_total_ms = 0.0
    new_total_ms = 0.0
    per_shape = []

    with torch.no_grad():
        for M, N, K, seed in shapes:
            inp = ref_impl.get_inputs(M=M, N=N, K=K, seed=seed)
            out_ref = ref(*inp)
            out_cand = cand(*inp)
            assert out_cand.shape == out_ref.shape and out_cand.dtype == out_ref.dtype, (
                f"Mismatch {out_cand.shape}/{out_cand.dtype} vs {out_ref.shape}/{out_ref.dtype}"
            )
            r_f = out_ref.float()
            c_f = out_cand.float()
            rel_l2 = float(((c_f - r_f).norm() / (r_f.norm() + 1e-6)).item())
            cos = float(torch.nn.functional.cosine_similarity(c_f.flatten(), r_f.flatten(), dim=0).item())
            ok = bool(torch.isfinite(out_cand).all().item() and rel_l2 <= 0.015 and cos >= 0.9998)
            all_ok = all_ok and ok
            max_rel = max(max_rel, rel_l2)
            max_cos_err = max(max_cos_err, 1.0 - cos)

            r_ms = bench_ms(ref, inp, warmup=6, iters=25)
            n_ms = bench_ms(cand, inp, warmup=10, iters=40)
            ref_total_ms += r_ms
            new_total_ms += n_ms
            tflops = (2.0 * M * N * K) / (n_ms * 1e9)
            per_shape.append(
                {
                    "shape": [M, N, K],
                    "rel_l2": round(rel_l2, 6),
                    "cos": round(cos, 7),
                    "ok": ok,
                    "ref_ms": round(r_ms, 4),
                    "new_ms": round(n_ms, 4),
                    "speedup": round(r_ms / max(n_ms, 1e-6), 3),
                    "tflops": round(tflops, 2),
                }
            )

    speedup = ref_total_ms / max(new_total_ms, 1e-6)
    metrics = {
        "task": "kb_fp8_gemm",
        "gpu": torch.cuda.get_device_name(0),
        "correct": all_ok,
        "max_rel_l2": round(max_rel, 6),
        "max_cos_err": round(max_cos_err, 7),
        "ref_ms": round(ref_total_ms, 4),
        "new_ms": round(new_total_ms, 4),
        "speedup": round(speedup, 3),
        "fast_1": bool(all_ok and speedup > 1.0),
        "shapes": per_shape,
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
