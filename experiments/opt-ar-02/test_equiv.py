"""Correctness tests for the optimizer harness.

1. grouped (batched Newton-Schulz) must produce the SAME weights as the
   per-parameter path -- it is a throughput change, not a math change.
2. norm-preserving NorMuon / Cautious must not rescale ||update||_F.
3. no variant may produce non-finite weights over a short run.
"""

from __future__ import annotations

import copy

import torch

from train_opt import VARIANTS, MuonPlus, _muon_direction, zeropower_via_newtonschulz5

SHAPES = [(1536, 512), (1536, 512), (512, 512), (512, 512), (2048, 512), (512, 1024)]


def make_params(dev="cuda", seed=0):
    torch.manual_seed(seed)
    return [torch.randn(*s, device=dev, requires_grad=True) * 0.02 for s in SHAPES]


def test_grouped_equivalence(dev="cuda") -> None:
    print("== grouped vs plain equivalence ==")
    for tag, kw in [
        ("vanilla", {}),
        ("pe_safe", dict(ns_mode="pe_safe")),
        ("ns_renorm", dict(ns_renorm=True)),
        ("cautious", dict(cautious=True)),
        ("normuon", dict(normuon=True)),
        ("mars", dict(mars=0.025)),
        ("hyperball", dict(hyperball=1.5, wd=0.0)),
    ]:
        torch.manual_seed(0)
        base = [p.detach().clone() for p in make_params(dev)]
        grads = [torch.randn_like(p) for p in base]

        pa = [p.clone().requires_grad_(True) for p in base]
        pb = [p.clone().requires_grad_(True) for p in base]
        oa = MuonPlus(pa, grouped=False, **kw)
        ob = MuonPlus(pb, grouped=True, **kw)
        for t in range(3):
            for p, g in zip(pa, grads):
                p.grad = (g * (1.0 + 0.1 * t)).clone()
            for p, g in zip(pb, grads):
                p.grad = (g * (1.0 + 0.1 * t)).clone()
            oa.step()
            ob.step()
        err = max(float((x - y).detach().abs().max()) for x, y in zip(pa, pb))
        rel = err / max(float(x.detach().abs().max()) for x in pa)
        status = "OK" if rel < 1e-5 else "MISMATCH"
        print(f"  {tag:<12} max_abs_diff={err:.3e} rel={rel:.3e}  {status}")
        assert rel < 1e-5, f"{tag}: grouped path diverges from plain ({rel:.2e})"


def test_norm_preserving(dev="cuda") -> None:
    print("\n== norm preservation of NorMuon / Cautious ==")
    torch.manual_seed(0)
    upd = torch.randn(1536, 512, device=dev)
    g = torch.randn(1536, 512, device=dev)
    base_group = dict(ns_steps=5, ns_mode="jordan", ns_renorm=False, normuon=False,
                      normuon_beta=0.95, cautious=False, eps=1e-8)
    ref = _muon_direction(upd, g, {}, dict(base_group), 1)
    n_ref = float(ref.norm())
    for tag, over in [("normuon", dict(normuon=True)), ("cautious", dict(cautious=True))]:
        grp = dict(base_group); grp.update(over)
        out = _muon_direction(upd, g, {}, grp, 1)
        n = float(out.norm())
        rel = abs(n - n_ref) / n_ref
        print(f"  {tag:<10} ||upd||={n:.4f} vs ref {n_ref:.4f}  rel_delta={rel:.3e}"
              f"  {'OK' if rel < 2e-2 else 'RESCALES LR'}")
        assert rel < 2e-2, f"{tag} rescales the update norm by {rel:.1%}"


def test_orth_finite(dev="cuda") -> None:
    print("\n== orthogonalizer finiteness over harsh spectra ==")
    torch.manual_seed(0)
    bad = []
    for decay in (0.0, 0.5, 1.0, 2.0, 3.0):
        for m, n in [(1536, 512), (512, 1024)]:
            k = min(m, n)
            s = torch.pow(torch.arange(1, k + 1, device=dev, dtype=torch.float32), -decay)
            G = (torch.randn(m, k, device=dev) * s) @ torch.randn(n, k, device=dev).T
            for mode in ("jordan", "pe_safe"):
                X = zeropower_via_newtonschulz5(G, 5, mode)
                if not torch.isfinite(X).all():
                    bad.append((decay, (m, n), mode))
    print(f"  non-finite: {bad if bad else 'none'}")
    assert not bad, f"non-finite orthogonalization: {bad}"


if __name__ == "__main__":
    test_grouped_equivalence()
    test_norm_preserving()
    test_orth_finite()
    print("\nALL TESTS PASSED")
