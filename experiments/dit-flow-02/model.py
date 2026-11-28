"""MMDiT-style dual-stream DiT for latent rectified flow (DESIGN.md §3.3, §4).

Every block has separate trainable image- and text-stream weights (adaLN-Zero, QKV, QK-RMSNorm,
out-proj, MLP); the streams meet only in joint attention over [txt; img]. The text hidden state is
rewritten by every block — the text pathway is NOT frozen across layers. The last block's text stream
is "pre-only" (its output is discarded, so it has no out-proj/MLP).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    in_ch: int = 4
    patch: int = 2
    dim: int = 384
    depth: int = 8
    heads: int = 6
    mlp_ratio: float = 4.0
    txt_dim: int = 512
    pooled_dim: int = 512
    n_res: int = 4
    rope_base: float = 10000.0


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


def rope_2d(h: int, w: int, head_dim: int, base: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial 2D RoPE over absolute latent-grid coords. Returns cos, sin of shape [h*w, head_dim/2]."""
    assert head_dim % 4 == 0
    quarter = head_dim // 4
    freqs = 1.0 / (base ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], dim=-1)  # [N, head_dim/2]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, N, D]; rotate interleaved pairs (x0,x1),(x2,x3),..."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class Stream(nn.Module):
    """One stream's (image or text) weights inside a joint block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, pre_only: bool = False):
        super().__init__()
        self.heads, self.head_dim, self.pre_only = heads, dim // heads, pre_only
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        n_mod = 2 if pre_only else 6
        self.ada = nn.Linear(dim, n_mod * dim)
        if not pre_only:
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            hidden = int(dim * mlp_ratio)
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def pre_attn(self, x: torch.Tensor, c: torch.Tensor):
        mods = self.ada(F.silu(c)).chunk(2 if self.pre_only else 6, dim=-1)
        h = modulate(self.norm1(x), mods[0], mods[1])
        B, N, _ = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype), v, mods

    def post_attn(self, x: torch.Tensor, attn_out: torch.Tensor, mods) -> torch.Tensor:
        _, _, gate_a, shift_m, scale_m, gate_m = mods
        x = x + gate_a[:, None] * self.proj(attn_out)
        return x + gate_m[:, None] * self.mlp(modulate(self.norm2(x), shift_m, scale_m))


class JointBlock(nn.Module):
    def __init__(self, cfg: DiTConfig, last: bool):
        super().__init__()
        self.img = Stream(cfg.dim, cfg.heads, cfg.mlp_ratio)
        self.txt = Stream(cfg.dim, cfg.heads, cfg.mlp_ratio, pre_only=last)

    def forward(self, img, txt, c, rope, attn_mask):
        qi, ki, vi, mi = self.img.pre_attn(img, c)
        qt, kt, vt, mt = self.txt.pre_attn(txt, c)
        cos, sin = rope
        qi, ki = apply_rope(qi, cos, sin), apply_rope(ki, cos, sin)  # RoPE on image tokens only
        q, k, v = torch.cat([qt, qi], 2), torch.cat([kt, ki], 2), torch.cat([vt, vi], 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        B, H, L, Dh = o.shape
        o = o.transpose(1, 2).reshape(B, L, H * Dh)
        Lt = txt.shape[1]
        img = self.img.post_attn(img, o[:, Lt:], mi)
        txt = None if self.txt.pre_only else self.txt.post_attn(txt, o[:, :Lt], mt)
        return img, txt


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000.0)[:, None] * freqs[None]
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))


class MMDiT(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.patch_embed = nn.Conv2d(cfg.in_ch, d, cfg.patch, cfg.patch)
        self.txt_in = nn.Linear(cfg.txt_dim, d)
        self.t_embed = TimestepEmbedder(d)
        self.y_embed = nn.Sequential(nn.Linear(cfg.pooled_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.res_embed = nn.Embedding(cfg.n_res, d)
        self.blocks = nn.ModuleList([JointBlock(cfg, last=(i == cfg.depth - 1)) for i in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(d, 2 * d)
        self.final_out = nn.Linear(d, cfg.patch * cfg.patch * cfg.in_ch)
        self._rope_cache: dict = {}
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        w = self.patch_embed.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.normal_(self.res_embed.weight, std=0.02)
        for blk in self.blocks:  # adaLN-Zero
            for s in (blk.img, blk.txt):
                nn.init.zeros_(s.ada.weight)
                nn.init.zeros_(s.ada.bias)
        for m in (self.final_ada, self.final_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _rope(self, h: int, w: int, device):
        key = (h, w, device)
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_2d(h, w, self.cfg.dim // self.cfg.heads, self.cfg.rope_base, device)
        return self._rope_cache[key]

    def forward(self, x, t, txt_tok, txt_mask, pooled, res_idx):
        """x: [B, C, H, W] noisy latent; t: [B]; txt_tok: [B, 77, 512]; txt_mask: [B, 77] bool;
        pooled: [B, 512]; res_idx: [B] long. Returns predicted velocity [B, C, H, W]."""
        B, C, H, W = x.shape
        p = self.cfg.patch
        h, w = H // p, W // p
        img = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, h*w, d]
        txt = self.txt_in(txt_tok.to(img.dtype))
        c = self.t_embed(t) + self.y_embed(pooled.to(img.dtype)) + self.res_embed(res_idx)
        rope = self._rope(h, w, x.device)
        keep = torch.cat([txt_mask, torch.ones(B, h * w, dtype=torch.bool, device=x.device)], dim=1)
        attn_mask = keep[:, None, None, :]  # mask padded text keys
        for blk in self.blocks:
            img, txt = blk(img, txt, c, rope, attn_mask)
        shift, scale = self.final_ada(F.silu(c)).chunk(2, dim=-1)
        out = self.final_out(modulate(self.final_norm(img), shift, scale))  # [B, h*w, p*p*C]
        out = out.view(B, h, w, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)
        return out
