"""Real captioned art image loader supporting multi-resolution resizing (64, 128, 256, 512)."""

from __future__ import annotations

from datasets import load_dataset
from PIL import Image
import torch
from torchvision import transforms

CANDIDATE_DATASETS = [
    ("reach-vb/pokemon-blip-captions", "image", "text"),
    ("lambdalabs/naruto-blip-captions", "image", "text"),
    ("Norod78/cartoon-blip-captions", "image", "text"),
    ("huggan/smithsonian_butterflies_subset", "image", "name"),
]


def load_captioned_images(max_samples: int = 512) -> tuple[list[Image.Image], list[str], str]:
    last_err = None
    for ds_name, img_col, txt_col in CANDIDATE_DATASETS:
        try:
            ds = load_dataset(ds_name, split="train")
            if img_col not in ds.column_names or txt_col not in ds.column_names:
                continue
            n = min(len(ds), max_samples)
            imgs = [ds[i][img_col].convert("RGB") for i in range(n)]
            caps = [str(ds[i][txt_col]) for i in range(n)]
            return imgs, caps, ds_name
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load any captioned image dataset: {last_err}")


def resize_to_tensor(img: Image.Image, res: int) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    return tf(img)
