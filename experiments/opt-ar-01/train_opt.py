"""Baseline 90-second H100 LLM pretraining with Muon + AdamW.
Edit the optimizer / update rule (e.g. Hyperball / Shampoo / SOAP / Cautious Muon /
Polar Express / MARS / adaptive curvature) to strictly lower val_bpb in 90s wall clock."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_eval import SEQ_LEN, TIME_BUDGET_S, evaluate_bpb, load_token_streams


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


class Block(nn.Module):
    def __init__(self, d: int = 512, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d * 4, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        g, u = self.w1(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w2(F.silu(g) * u)
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int = 151936, d: int = 512, depth: int = 8, n_heads: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, wd: float = 0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom)
                orth = zeropower_via_newtonschulz5(upd)
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


def main() -> None:
    torch.manual_seed(42)
    device = "cuda"
    train_ids, val_ids, bytes_per_tok = load_token_streams()
    train_ids = train_ids.to(device)

    model = TinyGPT().to(device)
    matrix_params = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "pos_emb" not in n]
    other_params = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "tok_emb" not in n and "pos_emb" not in n)]

    opt_muon = Muon(matrix_params, lr=0.02, momentum=0.95, wd=0.01)
    opt_adam = torch.optim.AdamW(other_params, lr=3e-3, betas=(0.85, 0.95), weight_decay=0.01)

    batch_size = 32
    max_start = len(train_ids) - SEQ_LEN - 2
    t_train = 0.0
    step = 0
    losses = []

    while t_train < TIME_BUDGET_S:
        t0 = time.perf_counter()
        starts = torch.randint(0, max_start, (batch_size,), device=device)
        offs = torch.arange(SEQ_LEN + 1, device=device)[None, :]
        chunk = train_ids[starts[:, None] + offs]
        x, y = chunk[:, :-1], chunk[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()
        torch.cuda.synchronize()

        dt = time.perf_counter() - t0
        if step >= 5:
            t_train += dt
        step += 1
        if step % 50 == 0:
            losses.append({"step": step, "train_loss": round(float(loss.item()), 4), "t_s": round(t_train, 2)})

    val_bpb = evaluate_bpb(model, val_ids, bytes_per_tok, device=device)
    metrics = {
        "gpu": torch.cuda.get_device_name(0),
        "val_bpb": round(val_bpb, 6),
        "steps": step,
        "train_time_s": round(t_train, 2),
        "tokens_M": round(step * batch_size * SEQ_LEN / 1e6, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "train_curve": losses[-10:],
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"val_bpb: {metrics['val_bpb']} | steps: {step} | tokens_M: {metrics['tokens_M']}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
