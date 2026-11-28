"""Find the bandwidth ceiling for the norm+rope kernel's access pattern."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from reference import get_init_inputs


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


def main():
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, max_s = get_init_inputs()
    B, S = 4, 2048
    m = B * S
    torch.manual_seed(0)
    ab = torch.randn(m, r_q + r_kv + d_rope, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn(r_q, device="cuda", dtype=torch.bfloat16)
    wkv = torch.randn(r_kv, device="cuda", dtype=torch.bfloat16)
    big = torch.randn(m, 1088, device="cuda", dtype=torch.bfloat16)

    print(f"{'op':<42} {'us':>8} {'GB/s':>8}")

    def show(name, fn, nbytes):
        t = time_fn(fn)
        print(f"  {name:<40} {t*1000:8.1f} {nbytes/(t*1e-3)/1e9:8.0f}")

    # Peak: fully contiguous read + write of the same volume.
    show("clone full [8192,1088] (contig r+w)", lambda: big.clone(), 2 * big.numel() * 2)
    show("empty_like+copy_ contig", lambda: big.copy_(ab), 2 * big.numel() * 2)
    # Column-slice copies: our kernel's read pattern.
    show("ab[:, :512].contiguous()", lambda: ab[:, :r_q].contiguous(), 2 * m * r_q * 2)
    show("ab[:, 512:1024].contiguous()", lambda: ab[:, r_q:r_q + r_kv].contiguous(), 2 * m * r_kv * 2)
    show("ab[:, 1024:].contiguous()", lambda: ab[:, r_q + r_kv:].contiguous(), 2 * m * d_rope * 2)
    # torch RMSNorm on the slices (reads the slice, writes a new tensor).
    sq = ab[:, :r_q]
    show("F.rms_norm(ab[:, :512])", lambda: F.rms_norm(sq, (r_q,), wq, 1e-6), 2 * m * r_q * 2)
    sq_c = sq.contiguous()
    show("F.rms_norm(contig [8192,512])", lambda: F.rms_norm(sq_c, (r_q,), wq, 1e-6), 2 * m * r_q * 2)
    # The whole a-side in torch, for reference against our fused kernel.
    skv = ab[:, r_q:r_q + r_kv]

    def torch_aside():
        a = F.rms_norm(sq, (r_q,), wq, 1e-6)
        b = F.rms_norm(skv, (r_kv,), wkv, 1e-6)
        pe = ab[:, r_q + r_kv:].view(B, S, d_rope)
        x1, x2 = pe[..., ::2], pe[..., 1::2]
        return a, b, x1, x2

    show("torch a-side (2x rms_norm + pe split)", torch_aside, 2 * (m * (r_q + r_kv) * 2 + m * d_rope * 2))

    # Does a plain elementwise kernel reach peak on this tensor size?
    show("big * 2.0", lambda: big * 2.0, 2 * big.numel() * 2)
    show("ab.sum(1)", lambda: ab.sum(1), ab.numel() * 2)


if __name__ == "__main__":
    main()
