"""Inspect Inkling-2-Mini config / processor / module tree (no weights needed beyond meta)."""
import json, os, sys, glob
import torch, transformers
from transformers import AutoConfig, AutoProcessor
MID = "thinkingmachines/Inkling-2-Mini"
out = {"torch": torch.__version__, "transformers": transformers.__version__,
       "cuda": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "HF_HOME": os.environ.get("HF_HOME")}
cfg = AutoConfig.from_pretrained(MID, trust_remote_code=True)
out["config"] = cfg.to_dict()
try:
    proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
    out["processor_class"] = type(proc).__name__
    ip = getattr(proc, "image_processor", None)
    out["image_processor"] = ip.to_dict() if ip is not None else None
    tok = getattr(proc, "tokenizer", proc)
    out["chat_template"] = getattr(tok, "chat_template", None) or getattr(proc, "chat_template", None)
except Exception as e:
    out["processor_error"] = repr(e)
from huggingface_hub import snapshot_download
p = snapshot_download(MID, local_files_only=True)
out["snapshot_files"] = sorted(os.path.relpath(f, p) for f in glob.glob(p + "/**", recursive=True) if os.path.isfile(f))
from accelerate import init_empty_weights
from transformers import AutoModelForImageTextToText, AutoModelForCausalLM
with init_empty_weights():
    try:
        m = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
    except Exception as e:
        out["i2t_err"] = repr(e)
        m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
out["model_class"] = type(m).__name__
names = [n for n, _ in m.named_modules()]
out["n_modules"] = len(names)
out["modules_head"] = [f"{n}: {type(mod).__name__}" for n, mod in list(m.named_modules())[:120]]
out["modules_tail"] = [f"{n}: {type(mod).__name__}" for n, mod in list(m.named_modules())[-40:]]
json.dump(out, open("experiments/ink2-vis-02/inspect.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("modules_head", "modules_tail", "snapshot_files", "chat_template")}, default=str)[:6000])
print("CHAT_TEMPLATE:", str(out.get("chat_template"))[:3000])
print("\n".join(out["modules_head"])); print("..."); print("\n".join(out["modules_tail"]))
