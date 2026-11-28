"""Report registers / spills / shared memory for compiled kernel variants."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_v2 as k2
import ref_impl


def main():
    B, H, T, D = 4, 16, 1024, 128
    q, k, v, g, beta = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=42)
    BH, C = B * H, 64
    NC = triton.cdiv(T, C)
    qf, kf, vf = q.view(BH, T, D), k.view(BH, T, D), v.view(BH, T, D)
    gf, bf = g.view(BH, T).float(), beta.view(BH, T).float()
    dev = q.device
    x = torch.empty((BH, NC, C, C), device=dev, dtype=q.dtype)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    o = torch.empty((BH, T, D), device=dev, dtype=q.dtype)

    print("kernel            cfg                       regs  spills  shared")
    for BV, nw, ns in itertools.product((16, 32, 64, 128), (2, 4, 8), (1, 2, 3)):
        NV = D // BV
        try:
            ker = k2._scan_output[(NV, BH)](qf, kf, vf, x, a, o, T, NC, D=D, C=C, BV=BV,
                                            num_warps=nw, num_stages=ns)
        except Exception as e:
            print(f"scan_output  BV={BV:3d} nw={nw} ns={ns}  FAIL {repr(e)[:60]}")
            continue
        print(f"scan_output       BV={BV:3d} nw={nw} ns={ns}        "
              f"{ker.n_regs:5d} {ker.n_spills:6d} {ker.metadata.shared:7d}")
    for NB, hier, nw, ns in itertools.product((4, 8, 16), (True, False), (4, 8), (2,)):
        nlev = (NB.bit_length() - 1) if hier else 0
        try:
            ker = k2._wy_inverse[(NC, BH)](kf, gf, bf, x, a, T, NC, D=D, C=C, NB=NB,
                                           NLEV=nlev, num_warps=nw, num_stages=ns)
        except Exception as e:
            print(f"wy_inverse NB={NB} hier={int(hier)} nw={nw}  FAIL {repr(e)[:60]}")
            continue
        print(f"wy_inverse        NB={NB:2d} hier={int(hier)} nw={nw} ns={ns}      "
              f"{ker.n_regs:5d} {ker.n_spills:6d} {ker.metadata.shared:7d}")


if __name__ == "__main__":
    main()
