"""Helpers for speculative-decoding draft models.

Qwen2.5-0.5B-Instruct and Qwen2.5-7B-Instruct share the exact same tokenizer (151,665 real
tokens) but pad their embedding matrices differently (151,936 vs 152,064 rows). vLLM refuses
mismatched vocab sizes, so we materialize a padded copy of the draft (zero rows for the
never-used padding ids) in a scratch dir on the worker. Real-token logits are unchanged, and
with greedy verification the target model alone decides every emitted token.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def padded_draft(draft_id: str, target_vocab: int, out_root: str = "/tmp/vllm_ar02_drafts") -> str:
    out = Path(out_root) / f"{draft_id.replace('/', '--')}-v{target_vocab}"
    if (out / "config.json").exists():
        return str(out)
    src = Path(snapshot_download(draft_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt"]))
    tmp = out.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.name != "config.json" and f.is_file():
            shutil.copy(f, tmp / f.name)
    for st in src.glob("*.safetensors"):
        tensors = load_file(str(st))
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            if name in tensors and tensors[name].shape[0] < target_vocab:
                w = tensors[name]
                pad = torch.zeros(target_vocab - w.shape[0], w.shape[1], dtype=w.dtype)
                tensors[name] = torch.cat([w, pad], 0).contiguous()
        save_file(tensors, str(tmp / st.name), metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text())
    cfg["vocab_size"] = target_vocab
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    tmp.rename(out)
    return str(out)
