"""Validate the Polar Express coefficient schedule against the Jordan quintic.

Measures how close X_k gets to the orthogonal polar factor of G for realistic
gradient spectra (fast-decaying singular values), in the same bf16 arithmetic
the optimizer uses. Lower err = better orthogonalization per matmul.
"""

from __future__ import annotations

import time

import torch

from train_opt import zeropower_via_newtonschulz5

SHAPES = [(1536, 512), (512, 512), (2048, 512), (512, 1024)]


def spectra_err(G: torch.Tensor, X: torch.Tensor) -> tuple[float, float]:
    """Deviation of X's singular values from 1, over G's numerical rank."""
    s = torch.linalg.svdvals(X.float())
    k = min(G.shape)
    s = s[:k]
    return float((s - 1.0).abs().mean()), float((s - 1.0).abs().max())


def main() -> None:
    torch.manual_seed(0)
    dev = "cuda"
    print(f"{'shape':>12} {'method':>10} {'steps':>6} {'mean|s-1|':>11} {'max|s-1|':>10} {'ms':>8}")
    for shape in SHAPES:
        m, n = shape
        # realistic gradient: low effective rank, power-law spectrum
        U = torch.randn(m, min(m, n), device=dev)
        V = torch.randn(n, min(m, n), device=dev)
        s = torch.pow(torch.arange(1, min(m, n) + 1, device=dev, dtype=torch.float32), -1.0)
        G = (U * s) @ V.T
        G = G / G.norm() * (min(m, n) ** 0.5)
        for mode in ("jordan", "pe"):
            for steps in (2, 3, 4, 5, 6):
                for _ in range(3):
                    zeropower_via_newtonschulz5(G, steps, mode)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    X = zeropower_via_newtonschulz5(G, steps, mode)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) / 20 * 1000
                mean_e, max_e = spectra_err(G, X)
                print(f"{str(shape):>12} {mode:>10} {steps:>6} {mean_e:>11.4f} {max_e:>10.4f} {ms:>8.3f}")
        print()


if __name__ == "__main__":
    main()


def stability_sweep() -> None:
    """Adversarial check: many spectra / scales, assert no inf/NaN and compare."""
    import itertools
    torch.manual_seed(1)
    dev = "cuda"
    print("\n=== stability sweep (decay exponent x shape) ===")
    print(f"{'decay':>7} {'shape':>12} {'jordan5':>9} {'pe5':>9} {'pe_safe5':>9} {'pe_safe3':>9}")
    bad = []
    for decay in (0.0, 0.25, 0.5, 1.0, 2.0):
        for shape in SHAPES:
            m, n = shape
            k = min(m, n)
            U = torch.randn(m, k, device=dev)
            V = torch.randn(n, k, device=dev)
            s = torch.pow(torch.arange(1, k + 1, device=dev, dtype=torch.float32), -decay)
            G = (U * s) @ V.T
            row = []
            for mode, steps in (("jordan", 5), ("pe", 5), ("pe_safe", 5), ("pe_safe", 3)):
                X = zeropower_via_newtonschulz5(G, steps, mode)
                if not torch.isfinite(X).all():
                    row.append(float("nan")); bad.append((decay, shape, mode, steps)); continue
                row.append(spectra_err(G, X)[0])
            print(f"{decay:>7} {str(shape):>12} " + " ".join(f"{v:>9.4f}" for v in row))
    print("\nnon-finite cases:", bad if bad else "none")
