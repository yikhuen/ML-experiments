"""MM-DiT (dual-stream) for pixel-space rectified flow. See DESIGN.md §4.

The text tokens get their own trainable weights in every block, and every block rewrites them (joint attention +
text MLP). Block l+1 therefore sees block l's text output, not the raw CLIP tokens.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: float = 10_000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def rope_2d(grid: int, head_dim: int, device, span: float = 64.0, theta: float = 10_000.0):
    """Axial 2D RoPE with coordinates normalized to a fixed span: pos = (i + 0.5) * span / grid."""
    d_axis = head_dim // 2
    freqs = 1.0 / theta ** (torch.arange(0, d_axis, 2, device=device, dtype=torch.float32) / d_axis)
    pos = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * span / grid
    py, px = torch.meshgrid(pos, pos, indexing="ij")
    ang = torch.cat([py.reshape(-1, 1) * freqs, px.reshape(-1, 1) * freqs], dim=-1)  # [N, head_dim/2]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    """fp32 RMSNorm used for QK-norm (autocast-safe)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Stream(nn.Module):
    """Per-modality weights of one MM-DiT block.

    ``kv_only=True`` is used for the text stream of the last block: its outputs are never read, so it only
    supplies keys/values (no Q, Proj or MLP). That means no parameter goes unused.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: float, kv_only: bool = False):
        super().__init__()
        self.heads = heads
        self.kv_only = kv_only
        hd = dim // heads
        self.mod = nn.Linear(dim, (2 if kv_only else 6) * dim)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, (2 if kv_only else 3) * dim)
        self.k_norm = RMSNorm(hd)
        if not kv_only:
            self.q_norm = RMSNorm(hd)
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            hidden = int(dim * mlp_ratio)
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def pre_attn(self, x: torch.Tensor, c: torch.Tensor):
        m = self.mod(c).chunk(2 if self.kv_only else 6, dim=-1)
        h = modulate(self.norm1(x), m[0], m[1])
        B, N, D = h.shape
        n = 2 if self.kv_only else 3
        qkv = self.qkv(h).view(B, N, n, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if self.kv_only:
            k, v = qkv[0], qkv[1]
            return None, self.k_norm(k), v, m
        q, k, v = qkv[0], qkv[1], qkv[2]
        return self.q_norm(q), self.k_norm(k), v, m

    def post_attn(self, x: torch.Tensor, o: torch.Tensor, m) -> torch.Tensor:
        B, H, N, hd = o.shape
        o = o.transpose(1, 2).reshape(B, N, H * hd)
        _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = m
        x = x + gate_msa[:, None] * self.proj(o)
        x = x + gate_mlp[:, None] * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class MMDiTBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, last: bool):
        super().__init__()
        self.img = Stream(cfg.dim, cfg.heads, cfg.mlp_ratio)
        self.txt = Stream(cfg.dim, cfg.heads, cfg.mlp_ratio, kv_only=last)

    def forward(self, x_img, x_txt, c, rope, key_mask):
        qi, ki, vi, mi = self.img.pre_attn(x_img, c)
        qt, kt, vt, mt = self.txt.pre_attn(x_txt, c)
        cos, sin = rope
        dt = vi.dtype
        qi, ki = apply_rope(qi, cos, sin).to(dt), apply_rope(ki, cos, sin).to(dt)
        k = torch.cat([kt.to(dt), ki], dim=2)
        v = torch.cat([vt, vi], dim=2)
        Lt = x_txt.shape[1]
        if qt is None:  # last block: only image queries
            oi = F.scaled_dot_product_attention(qi, k, v, attn_mask=key_mask)
            return self.img.post_attn(x_img, oi, mi), x_txt
        q = torch.cat([qt.to(dt), qi], dim=2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        ot, oi = o[:, :, :Lt], o[:, :, Lt:]
        return self.img.post_attn(x_img, oi, mi), self.txt.post_attn(x_txt, ot, mt)


class MMDiT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, p = cfg.dim, cfg.patch
        self.x_embed = nn.Linear(3 * p * p, D)
        self.txt_embed = nn.Linear(cfg.text_dim, D)  # trainable text input projection
        self.t_embed = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, D))
        self.pool_embed = nn.Sequential(nn.Linear(cfg.pooled_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.res_embed = nn.Embedding(cfg.n_res, D)
        self.blocks = nn.ModuleList([MMDiTBlock(cfg, last=(i == cfg.depth - 1)) for i in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Linear(D, 2 * D)
        self.final_out = nn.Linear(D, 3 * p * p)
        self._rope_cache: dict = {}
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        for m in list(self.t_embed) + list(self.pool_embed):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.res_embed.weight, std=0.02)
        for blk in self.blocks:  # adaLN-Zero
            for s in (blk.img, blk.txt):
                nn.init.zeros_(s.mod.weight)
                nn.init.zeros_(s.mod.bias)
        for m in (self.final_mod, self.final_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _rope(self, grid: int, device):
        key = (grid, str(device))
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_2d(grid, self.cfg.dim // self.cfg.heads, device, span=self.cfg.rope_span)
        return self._rope_cache[key]

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.cfg.patch
        x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def unpatchify(self, x: torch.Tensor, H: int) -> torch.Tensor:
        B = x.shape[0]
        p = self.cfg.patch
        G = H // p
        x = x.view(B, G, G, 3, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, 3, H, H)

    def forward(self, x, t, txt, txt_mask, pooled, res_id, return_txt_states: bool = False):
        B, _, H, W = x.shape
        assert H == W and H % self.cfg.patch == 0
        G = H // self.cfg.patch
        h_img = self.x_embed(self.patchify(x))
        h_txt = self.txt_embed(txt)
        c = self.t_embed(timestep_embedding(t)) + self.pool_embed(pooled) + self.res_embed(res_id)
        c = F.silu(c)
        rope = self._rope(G, x.device)
        img_mask = torch.ones(B, G * G, dtype=torch.bool, device=x.device)
        key_mask = torch.cat([txt_mask.bool(), img_mask], dim=1)[:, None, None, :]
        states = [h_txt] if return_txt_states else None
        for blk in self.blocks:
            h_img, h_txt = blk(h_img, h_txt, c, rope, key_mask)
            if return_txt_states:
                states.append(h_txt)
        shift, scale = self.final_mod(c).chunk(2, dim=-1)
        out = self.unpatchify(self.final_out(modulate(self.final_norm(h_img), shift, scale)), H)
        return (out, states) if return_txt_states else out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
