"""Inspect Inkling-2-Mini's config, processor, chat template and module tree.

Writes experiments/ink2-vis-03/inspect.json so later scripts can be written
against the real architecture instead of guesses.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoProcessor

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "inspect.json"

info: dict = {
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "hf_home": os.environ.get("HF_HOME"),
}


def save():
    OUT.write_text(json.dumps(info, indent=2, default=str))


try:
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    info["config"] = cfg.to_dict()
    info["config_class"] = type(cfg).__name__
    print("CONFIG CLASS", type(cfg).__name__)
    print(json.dumps(cfg.to_dict(), indent=1, default=str)[:6000])
except Exception:
    info["config_error"] = traceback.format_exc()
    print(info["config_error"])
save()

try:
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    info["processor_class"] = type(proc).__name__
    ip = getattr(proc, "image_processor", None)
    if ip is not None:
        info["image_processor"] = {"class": type(ip).__name__, **{k: v for k, v in ip.to_dict().items()}}
    tok = getattr(proc, "tokenizer", proc)
    info["tokenizer_class"] = type(tok).__name__
    tmpl = getattr(proc, "chat_template", None) or getattr(tok, "chat_template", None)
    info["chat_template"] = tmpl
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hiii"}]}]
    try:
        info["rendered_prompt"] = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        info["rendered_prompt_error"] = traceback.format_exc()
    info["special_tokens"] = tok.special_tokens_map if hasattr(tok, "special_tokens_map") else None
    print("PROCESSOR", info["processor_class"])
    print("RENDERED PROMPT:\n", info.get("rendered_prompt", info.get("rendered_prompt_error")))
except Exception:
    info["processor_error"] = traceback.format_exc()
    print(info["processor_error"])
save()

try:
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_ID, local_files_only=True)
    info["snapshot_files"] = sorted(str(p.relative_to(path)) for p in Path(path).rglob("*") if p.is_file())
    print("FILES", info["snapshot_files"])
except Exception:
    info["snapshot_error"] = traceback.format_exc()
save()

try:
    import transformers as T

    model = None
    errs = []
    for cls_name in ["AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM", "AutoModel"]:
        cls = getattr(T, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(
                MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
            )
            info["model_loader"] = cls_name
            break
        except Exception as e:
            errs.append(f"{cls_name}: {e!r}"[:800])
    info["model_load_errors"] = errs
    if model is not None:
        info["model_class"] = type(model).__name__
        info["n_params_B"] = sum(p.numel() for p in model.parameters()) / 1e9
        names = [(n, type(m).__name__) for n, m in model.named_modules()]
        # Keep the tree compact: first 400 modules + every module of layer 0 / last layer.
        info["module_head"] = names[:400]
        info["module_classes"] = sorted({c for _, c in names})
        info["top_children"] = [(n, type(m).__name__) for n, m in model.named_children()]
        print("MODEL", info["model_class"], info["n_params_B"], "B params")
        print("TOP", info["top_children"])
        print("CLASSES", info["module_classes"])
        print(torch.cuda.memory_allocated() / 1e9, "GB allocated")
except Exception:
    info["model_error"] = traceback.format_exc()
    print(info["model_error"])
save()
print("done")
