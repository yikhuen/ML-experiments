"""Developer checks: multi-shape correctness + per-stage timing breakdown.

Not used by bench.py; this is the iteration harness.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from model_new import (
    _ATTN_CFG,
    _LOG2E,
    _NORM_CFG,
    ModelNew,
    _launch_attn,
    _launch_norm_rope,
)
from reference import Model, get_init_inputs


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
        for (b, s) in [(4, 2048), (1, 2048), (2, 1024), (1, 128), (3, 777), (1, 1), (2, 65), (5, 130)]:
            x = torch.randn(b, s, init[0], device="cuda", dtype=torch.bfloat16)
            yr, yn = ref(x), new(x)
            err = (yr.float() - yn.float()).abs().max().item()
            rel = err / yr.float().abs().max().item()
            ok = torch.allclose(yr.float(), yn.float(), atol=2.5e-2, rtol=2.5e-2)
            fin = bool(torch.isfinite(yn).all())
            ok_all &= bool(ok and fin and yn.dtype == yr.dtype and yn.shape == yr.shape)
            print(f"  B={b:<2} S={s:<5} max_abs_err={err:.3e} rel={rel:.3e} finite={fin} allclose={ok}")
    print(f"  ALL OK: {ok_all}")
    return ok_all


def _stage_tensors(new, B, S):
    init = get_init_inputs()
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, _ = init
    m = B * S
    x = torch.randn(B, S, d_model, device="cuda", dtype=torch.bfloat16)
    x2 = x.reshape(m, d_model)
    wa = new._fused_a_weight()
    cos, sin = new._rope_tables(x.dtype)
    ab = F.linear(x2, wa)
    q_lat = torch.empty((m, r_q), device="cuda", dtype=torch.bfloat16)
    kv_lat = torch.empty((m, r_kv), device="cuda", dtype=torch.bfloat16)
    k_pe = torch.empty((B, S, d_rope), device="cuda", dtype=torch.bfloat16)
    _launch_norm_rope(ab, new.q_a_norm.weight, new.kv_a_norm.weight, cos, sin,
                      q_lat, kv_lat, k_pe, S, new.q_a_norm.eps)
    q = F.linear(q_lat, new.q_b_proj.weight).view(B, S, H, d_nope + d_rope)
    kv = F.linear(kv_lat, new.kv_b_proj.weight).view(B, S, H, d_nope + d_v)
    out = torch.empty((B, S, H, d_v), device="cuda", dtype=torch.bfloat16)
    return locals()


def tune_norm():
    init = get_init_inputs()
    torch.manual_seed(0)
    new = ModelNew(*init).cuda().to(torch.bfloat16).eval()
    t = _stage_tensors(new, 4, 2048)
    bytes_moved = t["ab"].numel() * 2 * 2  # read + write of ~equal volume
    print("\n== norm+rope kernel sweep ==")
    best = []
    with torch.no_grad():
        for br in [1, 2, 4, 8, 16]:
            for w in [1, 2, 4, 8]:
                cfg = {"BLOCK_ROWS": br, "num_warps": w, "num_stages": 2}
                fn = lambda c=cfg: _launch_norm_rope(
                    t["ab"], new.q_a_norm.weight, new.kv_a_norm.weight, t["cos"], t["sin"],
                    t["q_lat"], t["kv_lat"], t["k_pe"], 2048, new.q_a_norm.eps, cfg=c)
                try:
                    fn()
                    torch.cuda.synchronize()
                except Exception as exc:
                    print(f"  ROWS={br:<3} w={w}  FAIL {type(exc).__name__}")
                    continue
                dt = time_fn(fn)
                best.append((dt, br, w))
                print(f"  ROWS={br:<3} w={w}  {dt*1000:7.1f} us  {bytes_moved/dt/1e9:6.0f} GB/s")
    print(f"  best: ROWS={sorted(best)[0][1]} w={sorted(best)[0][2]} @ {sorted(best)[0][0]*1000:.1f} us")


def breakdown():
    init = get_init_inputs()
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, _ = init
    torch.manual_seed(0)
    new = ModelNew(*init).cuda().to(torch.bfloat16).eval()
    ref = Model(*init).cuda().to(torch.bfloat16).eval()
    B, S = 4, 2048
    m = B * S
    t = _stage_tensors(new, B, S)
    x = t["x"]

    print("\n== stage breakdown (B=4 S=2048) ==")
    with torch.no_grad():
        t_a = time_fn(lambda: F.linear(t["x2"], t["wa"]))
        t_norm = time_fn(lambda: _launch_norm_rope(
            t["ab"], new.q_a_norm.weight, new.kv_a_norm.weight, t["cos"], t["sin"],
            t["q_lat"], t["kv_lat"], t["k_pe"], S, new.q_a_norm.eps))
        t_qb = time_fn(lambda: F.linear(t["q_lat"], new.q_b_proj.weight))
        t_kvb = time_fn(lambda: F.linear(t["kv_lat"], new.kv_b_proj.weight))
        t_attn = time_fn(lambda: _launch_attn(
            t["q"], t["kv"], t["k_pe"], t["cos"], t["sin"], t["out"], new.scale * _LOG2E))
        o2 = t["out"].view(m, H * d_v)
        t_o = time_fn(lambda: F.linear(o2, new.o_proj.weight))
        t_total = time_fn(lambda: new(x))
        t_ref = time_fn(lambda: ref(x))

    attn_flops = B * H * S * S * 0.5 * 2 * ((d_nope + d_rope) + d_v)
    stages = {
        "gemm_a (fused qa+kva)": (t_a, 2 * m * d_model * (r_q + r_kv + d_rope)),
        "gemm_q_b": (t_qb, 2 * m * r_q * H * (d_nope + d_rope)),
        "gemm_kv_b": (t_kvb, 2 * m * r_kv * H * (d_nope + d_v)),
        "gemm_o": (t_o, 2 * m * H * d_v * d_model),
        "attn (flash)": (t_attn, attn_flops),
    }
    acc = 0.0
    for name, (dt, fl) in stages.items():
        acc += dt
        print(f"  {name:<24} {dt*1000:8.1f} us   {fl/dt/1e9:7.1f} TFLOP/s")
    acc += t_norm
    print(f"  {'norm+rope kernel':<24} {t_norm*1000:8.1f} us")
    print(f"  {'-- sum of stages':<24} {acc*1000:8.1f} us")
    print(f"  {'-- full ModelNew':<24} {t_total*1000:8.1f} us   (overhead {(t_total-acc)*1000:+.1f} us)")
    print(f"  {'-- reference':<24} {t_ref*1000:8.1f} us")
    print(f"  speedup: {t_ref/t_total:.2f}x   attn cfg={_ATTN_CFG} norm cfg={_NORM_CFG}")


if __name__ == "__main__":
    assert _ATTN_CFG["BLOCK_M"] % _ATTN_CFG["BLOCK_N"] == 0
    ok = correctness()
    tune_norm()
    breakdown()
    raise SystemExit(0 if ok else 1)
