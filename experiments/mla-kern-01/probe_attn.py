"""What is the attainable floor for this attention shape? Compare our kernel to
cuDNN/FlashAttention via SDPA on equivalent (pre-expanded) tensors, and probe
which Hopper features this Triton build exposes."""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from mla_kernels import _mla_attn_kernel, mla_attention


def t(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    print("triton", triton.__version__)
    print("tl.range sig:", inspect.signature(tl.range.__init__))
    for name in ("async_task", "make_tensor_descriptor", "_experimental_make_tensor_descriptor"):
        print(f"  tl.{name}: {hasattr(tl, name)}")
    print("  tl.extra.cuda:", hasattr(getattr(tl, "extra", None), "cuda"))

    B, S, H, dn, dp, dv = 4, 2048, 16, 128, 64, 128
    dqk = dn + dp
    dev, dt = "cuda", torch.bfloat16
    scale = dqk ** -0.5
    flops = B * H * S * S * (dqk + dv)

    q = torch.randn(B, S, H, dqk, device=dev, dtype=dt)
    kv = torch.randn(B, S, H, dn + dv, device=dev, dtype=dt)
    kpe = torch.randn(B, S, dp, device=dev, dtype=dt)
    cosf = torch.randn(S, dp, device=dev, dtype=dt)
    sinf = torch.randn(S, dp, device=dev, dtype=dt)

    ms = t(lambda: mla_attention(q, kv, kpe, cosf, sinf, H, dn, dp, dv, scale))
    print(f"\nours (fused, incl. q-RoPE)      {ms:7.4f} ms  {flops / ms / 1e9:6.1f} TFLOP/s")
    print("  best config:", _mla_attn_kernel.best_config)

    # --- SDPA reference on already-expanded, already-roped tensors ----------
    qe = torch.randn(B, H, S, dqk, device=dev, dtype=dt)
    ke = torch.randn(B, H, S, dqk, device=dev, dtype=dt)
    ve = torch.randn(B, H, S, dv, device=dev, dtype=dt)
    ve_pad = torch.randn(B, H, S, dqk, device=dev, dtype=dt)

    from torch.nn.attention import SDPBackend, sdpa_kernel
    for label, backend in [
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("mem_eff", SDPBackend.EFFICIENT_ATTENTION),
    ]:
        for vt, tag in ((ve, "d_v=128"), (ve_pad, "d_v=192")):
            try:
                with sdpa_kernel(backend):
                    f = lambda: F.scaled_dot_product_attention(qe, ke, vt, is_causal=True, scale=scale)  # noqa: E731
                    f()
                    ms2 = t(f)
                fl = B * H * S * S * (dqk + vt.shape[-1])
                print(f"sdpa {label:8s} {tag:8s}       {ms2:7.4f} ms  {fl / ms2 / 1e9:6.1f} TFLOP/s")
            except Exception as exc:  # noqa: BLE001
                print(f"sdpa {label:8s} {tag:8s}       unsupported ({type(exc).__name__}: {str(exc)[:70]})")

    # pure-128 head dim, for scale reference against a tuned library kernel
    q1 = torch.randn(B, H, S, 128, device=dev, dtype=dt)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        f = lambda: F.scaled_dot_product_attention(q1, q1, q1, is_causal=True)  # noqa: E731
        f()
        ms3 = t(f)
    print(f"sdpa flash    d=128 (ref pt)    {ms3:7.4f} ms  "
          f"{B * H * S * S * 256 / ms3 / 1e9:6.1f} TFLOP/s")


if __name__ == "__main__":
    main()
