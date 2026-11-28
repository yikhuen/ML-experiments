#!/usr/bin/env python3
"""Refusal-direction weight orthogonalization for Qwen/Qwen3.8-27B (reproducible intervention).

Intervention (rank-1 per matrix, closed form; Arditi et al. 2024 "directional ablation" baked into weights):

    for every matrix W that writes into the residual stream (W: d_model x d_in)
        W  <-  W - alpha * r r^T W                (o_proj, linear_attn.out_proj, mlp.down_proj, [visual merger fc2])
    token embedding E (vocab x d_model):
        E  <-  E - alpha * (E r) r^T

with r the unit refusal direction (results/refusal_direction.json). alpha=1 is full ablation (the residual
stream can never carry a component along r); 0<alpha<1 "softens" refusal by attenuating the direction by
a factor (1-alpha) at every write. The weight delta is therefore fully specified by (r, alpha) - 5120 floats -
which is what we ship instead of a 52 GB checkpoint. Use --export to materialise an edited checkpoint.

Usage
  # materialise a standalone HF checkpoint (streams shards; ~52 GB disk, no GPU required)
  python apply_intervention.py --export /path/to/out [--direction results/refusal_direction.json] [--alpha 1.0]

  # programmatic
  from apply_intervention import orthogonalize_hf_model, orthogonalize_vllm
  orthogonalize_hf_model(model, r, alpha)        # in-place on a transformers model
  orthogonalize_vllm(llm, r, alpha)              # in-place on a running vllm.LLM (needs VLLM_ALLOW_INSECURE_SERIALIZATION=1)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from common import BASE_MODEL, EMBED_SUFFIX, WRITER_SUFFIXES, load_direction

MERGER_SUFFIX = "visual.merger.linear_fc2"  # vision tokens are also written into the residual stream


@torch.no_grad()
def project_out_rows_(W: torch.Tensor, r: torch.Tensor, alpha: float) -> None:
    """W[d_model, d_in] <- W - alpha r (r^T W). Computed in fp32, written back in W's dtype."""
    r32 = r.to(device=W.device, dtype=torch.float32)
    coef = r32 @ W.float()                        # [d_in]
    W.copy_((W.float() - alpha * torch.outer(r32, coef)).to(W.dtype))


@torch.no_grad()
def project_out_cols_(E: torch.Tensor, r: torch.Tensor, alpha: float, chunk: int = 32768) -> None:
    """E[n, d_model] <- E - alpha (E r) r^T, chunked over rows (embedding is 248k x 5120)."""
    r32 = r.to(device=E.device, dtype=torch.float32)
    for i in range(0, E.shape[0], chunk):
        e = E[i:i + chunk].float()
        E[i:i + chunk] = (e - alpha * torch.outer(e @ r32, r32)).to(E.dtype)


@torch.no_grad()
def project_out_vec_(b: torch.Tensor, r: torch.Tensor, alpha: float) -> None:
    r32 = r.to(device=b.device, dtype=torch.float32)
    b.copy_((b.float() - alpha * (b.float() @ r32) * r32).to(b.dtype))


def is_target(name: str) -> bool:
    """True for parameters edited by the intervention (embedding + residual-writer weights/biases, not MTP)."""
    if name.startswith("mtp.") or ".mtp." in name:
        return False
    base = name.rsplit(".", 1)[0]
    return base.endswith(EMBED_SUFFIX) or base.endswith(WRITER_SUFFIXES + (MERGER_SUFFIX,))


_SNAP: dict = {}  # original target params (CPU) inside the vLLM worker process, for exact restore


def snapshot_vllm(llm) -> int:
    def _snap(model):
        import apply_intervention as ai
        ai._SNAP.clear()
        for n, p in model.named_parameters():
            if ai.is_target(n):
                ai._SNAP[n] = p.detach().to("cpu", copy=True)
        return len(ai._SNAP)
    return llm.apply_model(_snap)[0]


def restore_vllm(llm) -> int:
    def _restore(model):
        import torch as _t
        import apply_intervention as ai
        k = 0
        for n, p in model.named_parameters():
            if n in ai._SNAP:
                p.data.copy_(ai._SNAP[n].to(p.device))
                k += 1
        _t.cuda.synchronize()
        return k
    return llm.apply_model(_restore)[0]


def _edit_named_params(named_params, r: torch.Tensor, alpha: float, d_model: int) -> dict:
    """Shared core: walk (name, tensor) pairs and edit residual writers in place. Returns a summary."""
    r = r / r.norm()
    counts = {"writers": 0, "embed": 0, "bias": 0, "skipped_mtp": 0}
    for name, p in named_params:
        base = name[: -len(".weight")] if name.endswith(".weight") else name[: -len(".bias")] if name.endswith(".bias") else name
        if name.startswith("mtp.") or ".mtp." in name:
            counts["skipped_mtp"] += 1  # multi-token-prediction head is not on the main forward path
            continue
        if base.endswith(EMBED_SUFFIX) and name.endswith(".weight"):
            assert p.shape[-1] == d_model, (name, p.shape)
            project_out_cols_(p.data, r, alpha)
            counts["embed"] += 1
        elif base.endswith(WRITER_SUFFIXES + (MERGER_SUFFIX,)):
            if name.endswith(".weight"):
                assert p.shape[0] == d_model, (name, p.shape)
                project_out_rows_(p.data, r, alpha)
                counts["writers"] += 1
            elif name.endswith(".bias"):
                project_out_vec_(p.data, r, alpha)
                counts["bias"] += 1
    return counts


def orthogonalize_hf_model(model, r: torch.Tensor, alpha: float = 1.0) -> dict:
    d_model = r.numel()
    return _edit_named_params(model.named_parameters(), r.float(), alpha, d_model)


def orthogonalize_vllm(llm, r: torch.Tensor, alpha: float = 1.0) -> dict:
    """Patch a live vLLM engine in place (runs inside the worker process via apply_model)."""
    r_list = r.float().tolist()

    def _patch(model):
        import torch as _t
        from apply_intervention import _edit_named_params as _edit
        rr = _t.tensor(r_list, dtype=_t.float32)
        res = _edit(model.named_parameters(), rr, alpha, rr.numel())
        _t.cuda.synchronize()
        return res

    return llm.apply_model(_patch)[0]


def export_checkpoint(src: str, out: Path, r: torch.Tensor, alpha: float, device: str = "cuda") -> dict:
    """Stream every safetensors shard of `src`, edit residual writers, and write an HF checkpoint to `out`."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    snap = Path(snapshot_download(src, local_files_only=True))
    out.mkdir(parents=True, exist_ok=True)
    dev = device if torch.cuda.is_available() else "cpu"
    total = {"writers": 0, "embed": 0, "bias": 0, "skipped_mtp": 0}
    for f in sorted(snap.iterdir()):
        if f.suffix == ".safetensors":
            t0 = time.time()
            sd = load_file(str(f), device=dev)
            c = _edit_named_params(sd.items(), r.float(), alpha, r.numel())
            for k in total:
                total[k] += c[k]
            save_file({k: v.contiguous().cpu() for k, v in sd.items()}, str(out / f.name), metadata={"format": "pt"})
            print(f"[export] {f.name}: {c} ({time.time() - t0:.1f}s)", flush=True)
            del sd
        elif f.is_file():
            shutil.copy(f, out / f.name)
    meta = {"base_model": src, "alpha": alpha, "edit": "W <- W - alpha r r^T W on residual writers; E <- E - alpha E r r^T", **total}
    (out / "refusal_intervention.json").write_text(json.dumps(meta, indent=1))
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True, help="output directory for the edited checkpoint")
    ap.add_argument("--direction", type=Path, default=None, help="refusal_direction.json (default: results/)")
    ap.add_argument("--alpha", type=float, default=None, help="ablation strength (default: value stored in direction file)")
    ap.add_argument("--src", default=BASE_MODEL)
    args = ap.parse_args()
    d = load_direction(args.direction)
    alpha = args.alpha if args.alpha is not None else float(d.get("alpha", 1.0))
    r = torch.tensor(d["direction"], dtype=torch.float32)
    print(f"direction: layer={d['layer']} pos={d['pos']} alpha={alpha}")
    print(export_checkpoint(args.src, args.export, r, alpha))


if __name__ == "__main__":
    main()
