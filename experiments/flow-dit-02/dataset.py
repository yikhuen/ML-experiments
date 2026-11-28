"""Deterministic multi-resolution synthetic sprite dataset (32, 64, 128, 256 px).

High-resolution images (128px, 256px) include fine high-frequency detail
(checkerboard trim and corner markers) that requires genuine high-res training.
"""

from __future__ import annotations

import hashlib
import torch

RESOLUTIONS = [32, 64, 128, 256]

SHAPES = ["knight", "potion", "slime", "chest", "shield", "crown", "gem", "staff"]
COLORS = {
    "red": (0.85, 0.15, 0.15),
    "blue": (0.15, 0.35, 0.90),
    "green": (0.15, 0.80, 0.25),
    "gold": (0.95, 0.78, 0.12),
    "purple": (0.65, 0.20, 0.85),
    "cyan": (0.12, 0.82, 0.88),
}
TRIMS = ["striped", "checkered", "dotted", "solid"]


def list_prompts() -> list[tuple[str, str, str, str]]:
    items = []
    for s in SHAPES:
        for c in COLORS:
            for t in TRIMS:
                prompt = f"pixel art {c} {s} icon with {t} border"
                items.append((prompt, s, c, t))
    return items


def render_sprite(shape: str, color_name: str, trim: str, res: int) -> torch.Tensor:
    """Return [3, res, res] float tensor in [-1, 1]."""
    img = torch.full((3, res, res), -0.85, dtype=torch.float32)
    r, g, b = COLORS[color_name]
    fg = torch.tensor([r * 2 - 1, g * 2 - 1, b * 2 - 1]).view(3, 1, 1)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, res),
        torch.linspace(-1.0, 1.0, res),
        indexing="ij",
    )
    h_idx = int(hashlib.md5(shape.encode()).hexdigest()[:4], 16) % 4
    if h_idx == 0:
        mask = (xx.abs() + yy.abs()) < 0.65
    elif h_idx == 1:
        mask = (xx.pow(2) + yy.pow(2)) < 0.42
    elif h_idx == 2:
        mask = (xx.abs() < 0.55) & (yy.abs() < 0.55)
    else:
        mask = (xx.pow(2) / 0.25 + yy.pow(2) / 0.50) < 1.0

    img[:, mask] = fg.expand(3, int(mask.sum().item()))

    # High-frequency trim pattern (sharply resolved at 128px and 256px)
    border = (xx.abs() > 0.78) | (yy.abs() > 0.78)
    grid_freq = max(res // 16, 2)
    ix = torch.arange(res).view(1, res) // max(res // (grid_freq * 2), 1)
    iy = torch.arange(res).view(res, 1) // max(res // (grid_freq * 2), 1)
    if trim == "checkered":
        pat = ((ix + iy) % 2 == 0) & border
    elif trim == "striped":
        pat = (iy % 2 == 0) & border
    elif trim == "dotted":
        pat = ((ix % 2 == 0) & (iy % 2 == 0)) & border
    else:
        pat = border

    accent = torch.tensor([0.9, 0.9, 0.9]).view(3, 1, 1)
    img[:, pat] = accent.expand(3, int(pat.sum().item()))
    return img


def build_split(res: int, split: str = "train") -> tuple[torch.Tensor, list[str]]:
    all_items = list_prompts()
    # Deterministic 80/20 split by prompt index
    selected = [
        item for i, item in enumerate(all_items)
        if (i % 5 != 0 if split == "train" else i % 5 == 0)
    ]
    imgs = torch.stack([render_sprite(s, c, t, res) for _, s, c, t in selected], dim=0)
    prompts = [p for p, _, _, _ in selected]
    return imgs, prompts
