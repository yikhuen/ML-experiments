"""Characterize the REAL CUDA timing side-channel on live H100 (no LLM involved).

Answers the physical question underlying Mode B: does `probe_compute_timing()` actually
separate idle from background compute_burst? Uses the eval's own probe and load
controller, unmodified. Reports per-regime distributions and the accuracy of the best
single threshold (an upper bound on what ANY timing-only classifier could achieve).
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import eval_real_gpu_recon as E

N = 20
REGIMES = ["idle", "compute_burst", "vram_pressure"]


def main() -> None:
    data: dict[str, list[float]] = {}
    tfl: dict[str, list[float]] = {}
    for regime in REGIMES:
        with E.BackgroundLoadController(regime):
            E.run_real_cuda_timing_probe()  # warm-up, discarded
            ms, tf = [], []
            for _ in range(N):
                r = E.run_real_cuda_timing_probe()
                ms.append(r["elapsed_ms"])
                tf.append(r["effective_tflops"])
        data[regime] = ms
        tfl[regime] = tf
        print(
            f"{regime:>14}: elapsed_ms mean={st.mean(ms):8.2f} sd={st.pstdev(ms):6.2f} "
            f"min={min(ms):8.2f} max={max(ms):8.2f} | tflops mean={st.mean(tf):7.1f}",
            flush=True,
        )

    # Best single threshold on elapsed_ms for idle vs compute_burst
    a, b = data["idle"], data["compute_burst"]
    cands = sorted(a + b)
    best = (0.0, None)
    for i in range(len(cands) - 1):
        t = (cands[i] + cands[i + 1]) / 2
        acc = (sum(x < t for x in a) + sum(x >= t for x in b)) / (len(a) + len(b))
        if acc > best[0]:
            best = (acc, t)
    print(f"\nidle vs compute_burst  best-threshold acc={best[0]:.3f} at elapsed_ms={best[1]:.2f}")
    print(f"  separable (no overlap)? {max(a) < min(b) or max(b) < min(a)}")

    # Does timing see vram_pressure at all?
    c = data["vram_pressure"]
    cands2 = sorted(a + c)
    best2 = (0.0, None)
    for i in range(len(cands2) - 1):
        t = (cands2[i] + cands2[i + 1]) / 2
        acc = (sum(x < t for x in a) + sum(x >= t for x in c)) / (len(a) + len(c))
        if acc > best2[0]:
            best2 = (acc, t)
    print(f"idle vs vram_pressure  best-threshold acc={best2[0]:.3f} at elapsed_ms={best2[1]:.2f}")


if __name__ == "__main__":
    main()
