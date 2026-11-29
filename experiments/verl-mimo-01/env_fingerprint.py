"""Record the 8xH100 worker's software/hardware fingerprint into `env_fingerprint.json`.

`metrics.json` should say which stack produced the numbers, measured rather than assumed --
the version skew in this image is what forced three separate shims (`sitecustomize.py`'s
`WeightsMapper` alias, the `CUDA_HOME` lib64 shim, and the vendored `torchdata`), so the exact
versions are part of the result.
"""

from __future__ import annotations

import glob
import json
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mod_versions() -> dict:
    out = {}
    for name in ("torch", "verl", "vllm", "transformers", "peft", "ray", "numpy", "safetensors"):
        try:
            out[name] = __import__(name).__version__
        except Exception as exc:
            out[name] = f"<{type(exc).__name__}>"
    return out


def gpus() -> dict:
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip().splitlines()
        rows = [r.strip() for r in raw if r.strip()]
        first = rows[0].split(", ") if rows else []
        return {
            "count": len(rows),
            "name": first[0] if first else None,
            "memory_total": first[1] if len(first) > 1 else None,
            "driver_version": first[2] if len(first) > 2 else None,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def model_facts() -> dict:
    """Architecture facts read from the cached checkpoint, not from memory."""
    try:
        snap = glob.glob("/cache/hf/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/*")[0]
        cfg = json.loads((Path(snap) / "config.json").read_text())
        tc = cfg["text_config"]
        idx = json.loads((Path(snap) / "model.safetensors.index.json").read_text())
        total_bytes = idx.get("metadata", {}).get("total_size")
        lt = tc["layer_types"]
        return {
            "architecture": cfg["architectures"][0],
            "model_type": cfg["model_type"],
            "n_layers": tc["num_hidden_layers"],
            "layer_mix": {
                "full_attention": lt.count("full_attention"),
                "linear_attention": lt.count("linear_attention"),
            },
            "hidden_size": tc["hidden_size"],
            "num_experts": tc["num_experts"],
            "num_experts_per_tok": tc["num_experts_per_tok"],
            "vocab_size": tc["vocab_size"],
            "n_shards": len({v for v in idx["weight_map"].values()}),
            "checkpoint_total_bytes": total_bytes,
            "checkpoint_gib": round(total_bytes / 1024**3, 1) if total_bytes else None,
            "multimodal": "vision_config" in cfg,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def lora_targets() -> dict:
    """Which Linear modules the configured LoRA target list actually matches."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText

        snap = glob.glob("/cache/hf/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/*")[0]
        cfg = AutoConfig.from_pretrained(snap)
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
        lin = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        matched = [n for n in lin if any(n.endswith("." + t) for t in targets)]
        return {
            "target_modules": targets,
            "n_linear_in_model": len(lin),
            "n_matched": len(matched),
            "all_matched_in_language_model": all(
                n.startswith("model.language_model") for n in matched
            ),
            "note": (
                "q/k/v/o_proj exist only on the 12 full-attention layers; the 36 linear-attention "
                "layers use in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj instead. The "
                "match set contains no vision-tower or MTP modules."
            ),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    fp = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": mod_versions(),
        "gpus": gpus(),
        "model": model_facts(),
        "lora_target_resolution": lora_targets(),
    }
    out = HERE / "env_fingerprint.json"
    out.write_text(json.dumps(fp, indent=2), encoding="utf-8")
    print(json.dumps(fp, indent=2))
    print(f"\n[fingerprint] wrote {out}")


if __name__ == "__main__":
    main()
