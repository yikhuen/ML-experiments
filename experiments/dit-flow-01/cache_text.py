"""One-time CLIP text encoding -> cache/clip_text.pt (DESIGN §2).

train.py runs this file as a separate process, so CLIP is never constructed inside the training process.
transformers is imported lazily, which lets `captions_hash` be imported without pulling in CLIP.

    python cache_text.py --captions cache/captions.json --out cache/clip_text.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json

MODEL_ID = "openai/clip-vit-base-patch32"
MAX_LEN = 77


def captions_hash(captions: list[str]) -> str:
    return hashlib.sha256(json.dumps(captions, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> None:
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ds-name", default="")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    with open(args.captions, encoding="utf-8") as f:
        captions: list[str] = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = CLIPTokenizer.from_pretrained(MODEL_ID)
    model = CLIPTextModelWithProjection.from_pretrained(MODEL_ID).to(device).eval()

    @torch.no_grad()
    def encode(texts: list[str]):
        enc = tok(texts, padding="max_length", max_length=MAX_LEN, truncation=True, return_tensors="pt")
        out = model(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device))
        # last_hidden_state is already passed through CLIP's final LayerNorm in HF.
        return out.last_hidden_state.half().cpu(), out.text_embeds.half().cpu(), enc.attention_mask.bool()

    toks, pooled, masks = [], [], []
    for i in range(0, len(captions), args.batch):
        a, b, c = encode(captions[i : i + args.batch])
        toks.append(a)
        pooled.append(b)
        masks.append(c)
    null_tok, null_pooled, null_mask = encode([""])

    payload = {
        "tokens": torch.cat(toks),
        "pooled": torch.cat(pooled),
        "mask": torch.cat(masks),
        "null_tokens": null_tok,
        "null_pooled": null_pooled,
        "null_mask": null_mask,
        "meta": {
            "model_id": MODEL_ID,
            "revision": getattr(model.config, "_commit_hash", None),
            "ds_name": args.ds_name,
            "captions_sha256": captions_hash(captions),
            "n": len(captions),
            "tokenizer": {"padding": "max_length", "max_length": MAX_LEN, "truncation": True},
        },
    }
    torch.save(payload, args.out)
    print(
        f"[cache_text] encoded {len(captions)} captions with {MODEL_ID} -> {args.out} "
        f"tokens={tuple(payload['tokens'].shape)} max_len_used={int(payload['mask'].sum(1).max())}"
    )


if __name__ == "__main__":
    main()
