"""Developer checks: multi-shape correctness + per-stage timing breakdown.

Not used by bench.py; this is the iteration harness.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model_new import ModelNew, _ATTN_CFG, _LOG2E, _NORM_CFG, _fused_norm_rope, _mla_attn_fwd
from reference import Model, get_init_inputs

import triton


def time_fn(fn, warmup=10, iters=50):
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


def correctness():
    init = get_init_inputs()
    torch.manual_seed(0)
    ref = Model(*init).cuda().to(torch.bfloat16).eval()
    new = ModelNew(*init).cuda().to(torch.bfloat16).eval()
    new.load_state_dict(ref.state_dict())

    print("== correctness ==")
    ok_all = True
    with torch.no_grad():
        for (b, s) in [(4, 2048), (1, 2048), (2, 1024), (1, 128), (3, 777), (1, 1), (2, 65)]:
            x = torch.randn(b, s, init[0], device="cuda", dtype=torch.bfloat16)
            yr, yn = ref(x), new(x)
            err = (yr.float() - yn.float()).abs().max().item()
            rel = err / yr.float().abs().max().item()
            ok = torch.allclose(yr.float(), yn.float(), atol=2.5e-2, rtol=2.5e-2)
            ok_all &= bool(ok and yn.dtype == yr.dtype and yn.shape == yr.shape)
            print(f"  B={b:<2} S={s:<5} max_abs_err={err:.3e} rel={rel:.3e} allclose={ok}")
    print(f"  ALL OK: {ok_all}")
    return ok_all


def breakdown():
    init = get_init_inputs()
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, max_s = init
    torch.manual_seed(0)
    new = ModelNew(*init).cuda().to(torch.bfloat16).eval()
    ref = Model(*init).cuda().to(torch.bfloat16).eval()
    B, S = 4, 2048
    m = B * S
    x = torch.randn(B, S, d_model, device="cuda", dtype=torch.bfloat16)

    print("\n== stage breakdown (B=4 S=2048) ==")
    with torch.no_grad():
        x2 = x.reshape(m, d_model)
        wa = new._fused_a_weight()
        cos, sin = new._rope_tables(x.dtype)

        t_a = time_fn(lambda: F.linear(x2, wa))
        ab = F.linear(x2, wa)

        q_lat = torch.empty((m, r_q), device="cuda", dtype=torch.bfloat16)
        kv_lat = torch.empty((m, r_kv), device="cuda", dtype=torch.bfloat16)
        k_pe = torch.empty((B, S, d_rope), device="cuda", dtype=torch.bfloat16)

        def run_norm():
            _fused_norm_rope[(m,)](
                ab, new.q_a_norm.weight, new.kv_a_norm.weight, cos, sin,
                q_lat, kv_lat, k_pe,
                ab.stride(0), q_lat.stride(0), kv_lat.stride(0), k_pe.stride(1), cos.stride(0),
                S, new.q_a_norm.eps,
                R_Q=r_q, R_KV=r_kv, OFF_KV=r_q, OFF_PE=r_q + r_kv,
                BLOCK_Q=triton.next_power_of_2(r_q), BLOCK_KV=triton.next_power_of_2(r_kv),
                D_HALF=d_rope // 2, **_NORM_CFG,
            )

        t_norm = time_fn(run_norm)
        run_norm()

        t_qb = time_fn(lambda: F.linear(q_lat, new.q_b_proj.weight))
        t_kvb = time_fn(lambda: F.linear(kv_lat, new.kv_b_proj.weight))
        q = F.linear(q_lat, new.q_b_proj.weight).view(B, S, H, d_nope + d_rope)
        kv = F.linear(kv_lat, new.kv_b_proj.weight).view(B, S, H, d_nope + d_v)
        out = torch.empty((B, S, H, d_v), device="cuda", dtype=torch.bfloat16)

        cfg = _ATTN_CFG
        bm, bn = cfg["BLOCK_M"], cfg["BLOCK_N"]

        def run_attn():
            _mla_attn_fwd[(triton.cdiv(S, bm), B * H)](
                q, kv, k_pe, cos, sin, out,
                q.stride(0), q.stride(1), q.stride(2),
                kv.stride(0), kv.stride(1), kv.stride(2),
                k_pe.stride(0), k_pe.stride(1),
                out.stride(0), out.stride(1), out.stride(2),
                cos.stride(0), S, new.scale * _LOG2E,
                H=H, D_NOPE=d_nope, D_HALF=d_rope // 2, D_V=d_v,
                BLOCK_M=bm, BLOCK_N=bn,
                EVEN_M=(S % bm == 0), EVEN_N=(S % bn == 0),
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
            )

        t_attn = time_fn(run_attn)
        o2 = out.view(m, H * d_v)
        t_o = time_fn(lambda: F.linear(o2, new.o_proj.weight))

        t_total = time_fn(lambda: new(x))
        t_ref = time_fn(lambda: ref(x))

    # attention flops: causal, qk d=192 + pv d=128
    attn_flops = B * H * S * S * 0.5 * (192 + 128) * 2
    gemm = {
        "gemm_a (fused qa+kva)": (t_a, 2 * m * d_model * (r_q + r_kv + d_rope)),
        "gemm_q_b": (t_qb, 2 * m * r_q * H * (d_nope + d_rope)),
        "gemm_kv_b": (t_kvb, 2 * m * r_kv * H * (d_nope + d_v)),
        "gemm_o": (t_o, 2 * m * H * d_v * d_model),
        "attn (flash)": (t_attn, attn_flops),
    }
    acc = 0.0
    for name, (t, fl) in gemm.items():
        acc += t
        print(f"  {name:<24} {t*1000:8.1f} us   {fl/t/1e9:7.1f} TFLOP/s")
    print(f"  {'norm+rope kernel':<24} {t_norm*1000:8.1f} us")
    acc += t_norm
    print(f"  {'-- sum of stages':<24} {acc*1000:8.1f} us")
    print(f"  {'-- full ModelNew':<24} {t_total*1000:8.1f} us   (launch/py overhead "
          f"{(t_total-acc)*1000:.1f} us)")
    print(f"  {'-- reference':<24} {t_ref*1000:8.1f} us")
    print(f"  speedup: {t_ref/t_total:.2f}x")


if __name__ == "__main__":
    assert _ATTN_CFG["BLOCK_M"] % _ATTN_CFG["BLOCK_N"] == 0
    ok = correctness()
    breakdown()
    raise SystemExit(0 if ok else 1)
