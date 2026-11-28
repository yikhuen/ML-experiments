"""Frozen CLIP text-embedding cache, built once before the training loop (DESIGN.md §3.1).

The CLIP encoder is a frozen feature extractor. After `build_text_cache` returns, the encoder has been
deleted; `ENCODER_FORWARD_CALLS` counts every CLIP forward so the trainer can assert that zero
happen inside the grad-accumulation loop (DESIGN.md §3.2).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MAX_LEN = 77
CACHE_DTYPE = torch.bfloat16

ENCODER_FORWARD_CALLS = 0


@dataclass
class TextCache:
    tok: torch.Tensor  # [N+1, 77, 512]  last_hidden_state (post final LN)
    pooled: torch.Tensor  # [N+1, 512]   projected EOS embedding (text_embeds)
    mask: torch.Tensor  # [N+1, 77] bool attention mask (True = real token)
    null_idx: int  # index of the "" (unconditional) entry, == N
    sample_to_idx: torch.Tensor  # [num_samples] long: dataset sample -> unique-caption row
    meta: dict


def _meta(unique_captions: list[str]) -> dict:
    h = hashlib.sha256(json.dumps(unique_captions, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {
        "model_id": CLIP_ID,
        "revision": CLIP_REVISION,
        "max_length": MAX_LEN,
        "padding": "max_length",
        "truncation": True,
        "dtype": str(CACHE_DTYPE),
        "features": "last_hidden_state+text_embeds",
        "captions_sha256": h,
        "n_unique": len(unique_captions),
    }


@torch.no_grad()
def _encode(captions: list[str], device: torch.device, batch_size: int = 256):
    global ENCODER_FORWARD_CALLS
    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    tokenizer = AutoTokenizer.from_pretrained(CLIP_ID, revision=CLIP_REVISION)
    model = CLIPTextModelWithProjection.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval()
    model.requires_grad_(False)
    toks, pooled, masks = [], [], []
    for i in range(0, len(captions), batch_size):
        enc = tokenizer(
            captions[i : i + batch_size],
            padding="max_length",
            max_length=MAX_LEN,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        ENCODER_FORWARD_CALLS += 1
        toks.append(out.last_hidden_state.to(CACHE_DTYPE))
        pooled.append(out.text_embeds.to(CACHE_DTYPE))
        masks.append(enc["attention_mask"].bool())
    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(toks), torch.cat(pooled), torch.cat(masks)


def build_text_cache(captions: list[str], device: torch.device, cache_dir: Path | None = None) -> TextCache:
    """Dedupe captions, append the null caption, encode once (or load + validate from disk)."""
    unique = sorted(set(captions))
    row = {c: i for i, c in enumerate(unique)}
    sample_to_idx = torch.tensor([row[c] for c in captions], dtype=torch.long, device=device)
    meta = _meta(unique)
    all_caps = unique + [""]  # null entry last -> null_idx == len(unique)

    path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"text_cache_{meta['captions_sha256'][:16]}.pt"
    if path is not None and path.exists():
        blob = torch.load(path, map_location=device)
        if blob["meta"] != meta:
            raise RuntimeError(f"stale text cache {path}: meta mismatch {blob['meta']} != {meta}")
        tok, pooled, mask = blob["tok"], blob["pooled"], blob["mask"]
    else:
        tok, pooled, mask = _encode(all_caps, device)
        if path is not None:
            torch.save({"tok": tok, "pooled": pooled, "mask": mask, "meta": meta}, path)

    assert tok.shape == (len(all_caps), MAX_LEN, 512), tok.shape
    return TextCache(tok, pooled, mask, len(unique), sample_to_idx, meta)
