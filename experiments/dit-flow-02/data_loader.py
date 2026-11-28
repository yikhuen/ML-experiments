"""Captioned image loading + multi-resolution bucketing (DESIGN.md §2).

Changes vs. the starter loader (DESIGN.md §2.1):
  D1  one pinned dataset (name + revision); any load failure raises — no silent fallback chain.
  D3  short-side resize + center crop (no aspect squash); a bucket only admits images whose native
      short side is >= the bucket resolution (minus a small tolerance) — no upsampled "high-res".
  D6  resizing is done on the GPU in one place (the remote worker has a single CPU core).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    revision: str
    image_col: str
    text_col: str
    license: str


# Smoke-test dataset ONLY. License is CC BY-NC-SA 4.0 (non-commercial) and depicts third-party IP:
# it must not be used for the commercial model (DESIGN.md §2.1 D5, §8 O2).
SMOKE_DATASET = DatasetSpec(
    name="reach-vb/pokemon-blip-captions",
    revision="3790f29981f74ca26bf11662048342e19c5b615e",
    image_col="image",
    text_col="text",
    license="cc-by-nc-sa-4.0",
)


def load_captioned_images(
    spec: DatasetSpec = SMOKE_DATASET, max_samples: int | None = None
) -> tuple[list[Image.Image], list[str], dict]:
    """Load (images, captions, provenance). Raises on any failure — no fallback datasets."""
    from datasets import load_dataset

    ds = load_dataset(spec.name, split="train", revision=spec.revision)
    missing = {spec.image_col, spec.text_col} - set(ds.column_names)
    if missing:
        raise RuntimeError(f"{spec.name}@{spec.revision} missing columns {missing}")
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    imgs = [ds[i][spec.image_col].convert("RGB") for i in range(n)]
    caps = [str(ds[i][spec.text_col]) for i in range(n)]
    prov = {"dataset": spec.name, "revision": spec.revision, "license": spec.license, "n_images": n}
    return imgs, caps, prov


def _to_square_gpu(img: Image.Image, device: torch.device) -> torch.Tensor:
    """PIL -> float [3, s, s] in [0, 1] on device, center-cropped to its short side."""
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).to(device)
    x = x.permute(2, 0, 1).float().div_(255.0)
    h, w = x.shape[1:]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return x[:, top : top + s, left : left + s]


def build_bucket_pixels(
    imgs: list[Image.Image],
    resolutions: tuple[int, ...],
    device: torch.device,
    tolerance: float = 0.1,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Return {res: (pixels [N_r, 3, r, r] in [-1, 1], source indices [N_r])}.

    Image i is eligible for bucket r iff min(H_i, W_i) >= r * (1 - tolerance)  (DESIGN.md §2.2).
    """
    pix: dict[int, list[torch.Tensor]] = {r: [] for r in resolutions}
    idx: dict[int, list[int]] = {r: [] for r in resolutions}
    for i, img in enumerate(imgs):
        x = _to_square_gpu(img, device)
        s = x.shape[-1]
        for r in resolutions:
            if s >= r * (1.0 - tolerance):
                y = F.interpolate(x[None], size=(r, r), mode="bicubic", antialias=True, align_corners=False)
                pix[r].append(y[0].clamp_(0, 1).mul_(2).sub_(1))
                idx[r].append(i)
    out = {}
    for r in resolutions:
        if not pix[r]:
            raise RuntimeError(f"bucket {r}px has no eligible images (no upsampling allowed)")
        out[r] = (torch.stack(pix[r]), torch.tensor(idx[r], dtype=torch.long, device=device))
    return out


def resize_to_tensor(img: Image.Image, res: int) -> torch.Tensor:
    """CPU single-image path: short-side resize + center crop to [3, res, res] in [-1, 1]."""
    x = _to_square_gpu(img, torch.device("cpu"))
    y = F.interpolate(x[None], size=(res, res), mode="bicubic", antialias=True, align_corners=False)
    return y[0].clamp_(0, 1).mul_(2).sub_(1)
