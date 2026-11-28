"""Probe Inkling-2-Mini's architecture so the target neuron path can be verified.

Writes experiments/ink2-vis-01/probe.json with config, processor info, chat
template, and the module paths around layer 13 / expert 81.
"""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import torch

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "probe.json"
LAYER, EXPERT, NEURON = 13, 81, 148

report: dict = {"model_id": MODEL_ID, "hf_home": os.environ.get("HF_HOME")}


def dump():
    OUT.write_text(json.dumps(report, indent=2, default=str))


try:
    import transformers
    from transformers import AutoConfig, AutoProcessor

    report["versions"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    report["config"] = cfg.to_dict()
    dump()

    try:
        proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        report["processor_class"] = type(proc).__name__
        ip = getattr(proc, "image_processor", None)
        if ip is not None:
            report["image_processor"] = {k: v for k, v in ip.to_dict().items()}
        report["chat_template"] = getattr(proc, "chat_template", None) or getattr(
            getattr(proc, "tokenizer", None), "chat_template", None
        )
    except Exception:
        report["processor_error"] = traceback.format_exc()
    dump()

    # Build on meta device to inspect structure without loading weights.
    from accelerate import init_empty_weights
    from transformers import AutoModelForImageTextToText

    with init_empty_weights():
        try:
            model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
        except Exception:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    report["model_class"] = type(model).__name__

    names = [(n, type(m).__name__) for n, m in model.named_modules()]
    report["num_modules"] = len(names)
    # Top-level children and first-level grandchildren
    report["top_modules"] = [
        (n, t) for n, t in names if n.count(".") <= 2 and "layers." not in n
    ]
    # Everything in decoder layer 13 that isn't a non-target expert
    l13 = []
    for n, m in model.named_modules():
        if f"layers.{LAYER}." not in n and not n.endswith(f"layers.{LAYER}"):
            continue
        if ".experts." in n and f".experts.{EXPERT}" not in n:
            continue
        shapes = {
            pn: list(p.shape) for pn, p in m.named_parameters(recurse=False)
        }
        l13.append({"name": n, "type": type(m).__name__, "params": shapes})
    report["layer13_modules"] = l13
    # Param names/shapes for layer 13 (handles fused-expert implementations)
    report["layer13_params"] = {
        n: list(p.shape)
        for n, p in model.named_parameters()
        if f"layers.{LAYER}." in n and (".experts." not in n or f".experts.{EXPERT}." in n)
    }
    report["lm_head"] = [
        (n, list(p.shape)) for n, p in model.named_parameters() if "lm_head" in n
    ]
    # Source of the MoE / MLP classes for layer 13, to see the activation fn
    import inspect

    srcs = {}
    for n, m in model.named_modules():
        if n.endswith(f"layers.{LAYER}.mlp") or n.endswith(f"layers.{LAYER}.block_sparse_moe") or (
            f"layers.{LAYER}." in n and n.endswith(f"experts.{EXPERT}")
        ):
            try:
                srcs[n] = inspect.getsource(type(m))
            except Exception as e:
                srcs[n] = repr(e)
    report["layer13_sources"] = srcs
    # Model repo files (look for neuron/feature annotations, R-lens, etc.)
    from huggingface_hub import list_repo_files

    try:
        report["repo_files"] = list_repo_files(MODEL_ID)
    except Exception:
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(MODEL_ID, local_files_only=True))
        report["repo_files"] = [str(f.relative_to(p)) for f in p.rglob("*") if f.is_file()]
except Exception:
    report["error"] = traceback.format_exc()
finally:
    dump()
    print(json.dumps({k: (v if k in ("error", "model_class", "versions", "processor_class") else "...") for k, v in report.items()}, indent=2))
