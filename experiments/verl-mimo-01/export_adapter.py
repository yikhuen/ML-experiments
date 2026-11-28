"""Convert a verl FSDP LoRA-only checkpoint into a PEFT adapter dir that vLLM can load.

Why not `python -m verl.model_merger`? Its `save_hf_model_and_tokenizer()` instantiates the
*entire* base model on CPU (`to_empty(device="cpu")`) and then re-serialises every base weight
alongside the adapter. For Qwen3.5-122B-A10B that is ~250 GB of host RAM and disk for the sake
of a ~100 MiB adapter. This script touches only the LoRA tensors.

Input  (verl `trainer.default_local_dir/global_step_N/actor/`):
    fsdp_config.json                     -> world_size
    lora_train_meta.json                 -> r / lora_alpha / task_type
    model_world_size_<W>_rank_<i>.pt     -> per-rank (possibly DTensor) state dicts

Output (consumed by `eval_mimo.py --lora <out>`):
    adapter_config.json
    adapter_model.safetensors
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor


def merge_by_placement(tensors: list[torch.Tensor], placement) -> torch.Tensor:
    if placement.is_replicate():
        return tensors[0]
    if placement.is_shard():
        return torch.cat(tensors, dim=placement.dim).contiguous()
    raise NotImplementedError(f"unsupported placement {placement}")


def load_lora_state(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    cfg_path = ckpt_dir / "fsdp_config.json"
    if not cfg_path.exists():
        raise SystemExit(f"missing {cfg_path}; is {ckpt_dir} a verl actor checkpoint dir?")
    world_size = json.loads(cfg_path.read_text())["world_size"]

    shards: dict[str, list[torch.Tensor]] = defaultdict(list)
    placements: dict[str, object] = {}

    for rank in range(world_size):
        p = ckpt_dir / f"model_world_size_{world_size}_rank_{rank}.pt"
        if not p.exists():
            raise SystemExit(f"missing shard {p}")
        sd = torch.load(p, map_location="cpu", weights_only=False)
        for k, v in sd.items():
            if "lora_" not in k and ".adapter_" not in k:
                continue
            if isinstance(v, DTensor):
                shards[k].append(v._local_tensor.to(torch.bfloat16))
                placements[k] = v.placements[-1]
            else:
                shards[k].append(v.to(torch.bfloat16))
                placements[k] = None
        del sd

    if not shards:
        raise SystemExit(f"no LoRA tensors found in {ckpt_dir}")

    merged: dict[str, torch.Tensor] = {}
    for k, parts in shards.items():
        pl = placements[k]
        merged[k] = parts[0] if pl is None else merge_by_placement(parts, pl)
    return merged


def to_peft(merged: dict[str, torch.Tensor], meta: dict, base_model: str) -> tuple[dict, dict]:
    params: dict[str, torch.Tensor] = {}
    targets: set[str] = set()
    for name, tensor in merged.items():
        key = name.replace(".default.weight", ".weight")
        parts = key.split(".")
        # ...<module>.lora_A.weight  ->  module name is 3 from the end
        if len(parts) >= 3:
            targets.add(parts[-3])
        params[key] = tensor

    ranks = {t.shape[0] if ".lora_A." in k else t.shape[1] for k, t in params.items()}
    inferred_rank = min(ranks) if ranks else 0

    cfg = {
        "peft_type": "LORA",
        "task_type": meta.get("task_type", "CAUSAL_LM"),
        "base_model_name_or_path": base_model,
        "r": int(meta.get("r", inferred_rank)),
        "lora_alpha": int(meta.get("lora_alpha", 2 * inferred_rank)),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(targets),
        "modules_to_save": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    if cfg["task_type"].startswith("TaskType."):
        cfg["task_type"] = cfg["task_type"].split(".", 1)[1]
    return cfg, params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to global_step_N/actor")
    ap.add_argument("--out", required=True, help="output PEFT adapter dir")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-122B-A10B")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    merged = load_lora_state(ckpt)

    meta_path = ckpt / "lora_train_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not meta:
        print(f"[export] WARNING: no {meta_path}; inferring rank/alpha from tensor shapes")

    cfg, params = to_peft(merged, meta, args.base_model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(params, str(out / "adapter_model.safetensors"))

    n_bytes = sum(t.numel() * t.element_size() for t in params.values())
    print(f"[export] {len(params)} tensors, {n_bytes / 1024**2:.1f} MiB -> {out}")
    print(f"[export] r={cfg['r']} alpha={cfg['lora_alpha']} target_modules={cfg['target_modules']}")
    nonzero = sum(1 for t in params.values() if t.abs().sum().item() > 0)
    print(f"[export] tensors with non-zero values: {nonzero}/{len(params)} (lora_B starts at zero)")


if __name__ == "__main__":
    main()
