"""Per-stage latency breakdown for ModelNew (H100)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mla_kernels import _fused_norm_rope_k_kernel, _mla_attn_kernel, fused_norm_rope_k, mla_attention
from model_new import ModelNew
from reference import get_init_inputs, get_inputs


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
    torch.manual_seed(0)
    m = ModelNew(*get_init_inputs()).cuda().to(torch.bfloat16).eval()
    (x,) = get_inputs()
    B, S, _ = x.shape
    H, dn, dp, dv = m.num_heads, m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim

    with torch.no_grad():
        total = t(lambda: m(x))
        cos, sin, cos_f, sin_f = m._rope_table(x.dtype)
        xf = x.reshape(-1, m.d_model)
        wa, wqb = m._fused_a_weight(), m._q_b_weight()

        ca = F.linear(xf, wa)
        norm = lambda: fused_norm_rope_k(  # noqa: E731
            ca, m.q_a_norm.weight, m.kv_a_norm.weight, cos, sin,
            m.q_lora_rank, m.kv_lora_rank, dp, S, 1e-6)
        q_lat, kv_lat, k_pe = norm()
        q = F.linear(q_lat, wqb)
        kv = F.linear(kv_lat, m.kv_b_proj.weight)
        qv, kvv, pv = q.view(B, S, H, dn + dp), kv.view(B, S, H, dn + dv), k_pe.view(B, S, dp)
        out = mla_attention(qv, kvv, pv, cos_f, sin_f, H, dn, dp, dv, m.scale)
        attn = lambda: mla_attention(qv, kvv, pv, cos_f, sin_f, H, dn, dp, dv, m.scale, out=out)  # noqa: E731
        ov = out.view(-1, H * dv)

        stages = {
            "gemm_a (fused q_a|kv_a)": lambda: F.linear(xf, wa),
            "triton norm+rope_k": norm,
            "gemm q_b": lambda: F.linear(q_lat, wqb),
            "gemm kv_b": lambda: F.linear(kv_lat, m.kv_b_proj.weight),
            "triton flash attn": attn,
            "gemm o_proj": lambda: F.linear(ov, m.o_proj.weight),
        }
        print(f"{'stage':28s} {'ms':>8s}  {'% total':>7s}")
        acc = 0.0
        for name, fn in stages.items():
            ms = t(fn)
            acc += ms
            print(f"{name:28s} {ms:8.4f}  {100 * ms / total:6.1f}%")
        print(f"{'sum of stages':28s} {acc:8.4f}")
        print(f"{'full forward':28s} {total:8.4f}")

        print("best norm config: ", _fused_norm_rope_k_kernel.best_config)
        print("best flash config:", _mla_attn_kernel.best_config)
        flops = B * H * S * S * ((dn + dp) + dv)  # causal -> 2 * S^2/2 MACs per dim
        ms = t(attn)
        print(f"attn: {ms:.4f} ms -> {flops / (ms * 1e-3) / 1e12:.1f} TFLOP/s")
        gemm_flops = 2 * B * S * (m.d_model * (m.q_lora_rank + m.kv_lora_rank + dp)
                                  + m.q_lora_rank * H * (dn + dp)
                                  + m.kv_lora_rank * H * (dn + dv)
                                  + H * dv * m.d_model)
        print(f"total fwd: {total:.4f} ms -> "
              f"{(gemm_flops + flops) / (total * 1e-3) / 1e12:.1f} TFLOP/s effective")


if __name__ == "__main__":
    main()
