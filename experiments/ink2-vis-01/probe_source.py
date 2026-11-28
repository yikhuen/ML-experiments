"""Copy modeling/processing source + model card back so neuron paths can be verified offline."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "probe_source.json"

out: dict = {}
snap = Path(snapshot_download(MODEL_ID, local_files_only=True))
for f in ["README.md", "generation_config.json", "processor_config.json", "tokenizer_config.json",
          "hf_quant_config.json", ".eval_results/Inkling-2-Mini.yaml", "special_tokens_map.json"]:
    p = snap / f
    out[f] = p.read_text(errors="replace") if p.exists() else None
idx = json.loads((snap / "model.safetensors.index.json").read_text())
out["weight_keys_layer13_mlp"] = sorted(k for k in idx["weight_map"] if "layers.13.mlp" in k)[:200]

import transformers.models as tm

mods = {}
for name in ["inkling2_loop", "inkling2_vision", "inkling2"]:
    try:
        pkg = __import__(f"transformers.models.{name}", fromlist=["*"])
        d = Path(pkg.__file__).parent
        for py in sorted(d.glob("*.py")):
            mods[f"{name}/{py.name}"] = py.read_text()
    except Exception as e:
        mods[name] = repr(e)
out["sources"] = mods
OUT.write_text(json.dumps(out, indent=1))
print({k: (len(v) if isinstance(v, str) else v) for k, v in out.items() if k != "sources"})
print({k: len(v) for k, v in mods.items()})
