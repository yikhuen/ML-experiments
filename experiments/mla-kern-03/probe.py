"""Diagnose the attention kernel: emitted instruction mix, resources, Triton features."""

from __future__ import annotations

import inspect
import re

import torch
import triton
import triton.language as tl

from model_new import _ATTN_CFG, _LOG2E, _launch_attn, _mla_attn_fwd
from reference import get_init_inputs


def feature_probe():
    print("== triton feature probe ==")
    print(f"  triton {triton.__version__}")
    for name in ["range", "async_task", "assume", "interleave", "join"]:
        print(f"  tl.{name}: {hasattr(tl, name)}")
    try:
        sig = inspect.signature(tl.range)
        print(f"  tl.range signature: {sig}")
    except Exception as exc:
        print(f"  tl.range signature: {exc}")
    try:
        sig = inspect.signature(triton.Config.__init__)
        print(f"  triton.Config signature: {sig}")
    except Exception as exc:
        print(f"  Config signature: {exc}")
    print(f"  device smem/SM: {torch.cuda.get_device_properties(0).shared_memory_per_block_optin} B optin")


def kernel_stats():
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, max_s = get_init_inputs()
    B, S = 4, 2048
    dh = d_rope // 2
    q = torch.randn(B, S, H, d_nope + d_rope, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(B, S, H, d_nope + d_v, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.randn(B, S, d_rope, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(B, S, H, d_v, device="cuda", dtype=torch.bfloat16)
    cfg = dict(_ATTN_CFG)
    bm, bn = cfg.pop("BLOCK_M"), cfg.pop("BLOCK_N")
    k = _mla_attn_fwd[(triton.cdiv(S, bm), B * H)](
        q, kv, k_pe, cos, sin, out,
        q.stride(0), q.stride(1), q.stride(2),
        kv.stride(0), kv.stride(1), kv.stride(2),
        k_pe.stride(0), k_pe.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        cos.stride(0), S, (d_nope + d_rope) ** -0.5 * _LOG2E,
        H=H, D_NOPE=d_nope, D_HALF=dh, D_V=d_v,
        BLOCK_M=bm, BLOCK_N=bn, EVEN_M=True, EVEN_N=True, **cfg,
    )
    torch.cuda.synchronize()

    print("\n== compiled attention kernel ==")
    if k is None or not hasattr(k, "asm"):
        print(f"  (launch returned {type(k)}, no asm available)")
        return
    md = k.metadata
    print(f"  num_warps={md.num_warps} num_stages={md.num_stages} "
          f"shared={getattr(md, 'shared', '?')} regs={getattr(k, 'n_regs', '?')} "
          f"spills={getattr(k, 'n_spills', '?')}")
    ptx = k.asm["ptx"]
    counts = {}
    for pat in [r"wgmma\.mma_async", r"mma\.sync", r"ex2\.approx", r"shfl\.sync",
                r"ld\.global", r"st\.global", r"ld\.shared", r"st\.shared",
                r"cp\.async\.bulk", r"cp\.async", r"barrier\.", r"cvt\.rn\.bf16"]:
        counts[pat] = len(re.findall(pat, ptx))
    for pat, n in counts.items():
        print(f"  {pat:<24} {n}")
    shapes = sorted(set(re.findall(r"wgmma\.mma_async\.sync\.aligned\.(m\d+n\d+k\d+)", ptx)))
    print(f"  wgmma shapes: {shapes}")
    shapes2 = sorted(set(re.findall(r"mma\.sync\.aligned\.(m\d+n\d+k\d+)", ptx)))
    print(f"  mma.sync shapes: {shapes2}")


if __name__ == "__main__":
    feature_probe()
    kernel_stats()
