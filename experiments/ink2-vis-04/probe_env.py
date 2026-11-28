"""Inspect chat template tail, model card usage, and transformers modeling source."""
import os, re, inspect, importlib
from huggingface_hub import snapshot_download
p = snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True)
t = open(os.path.join(p, "chat_template.jinja")).read()
print("==== chat_template tail\n", t[4800:])
rd = open(os.path.join(p, "README.md")).read()
# print headings + sections mentioning usage / transformers / system prompt / vision / quant
print("==== README headings"); print("\n".join(l for l in rd.splitlines() if l.startswith("#")))
for kw in ["transformers", "system prompt", "System prompt", "image", "NVFP4", "backward", "gradient", "max_pixels", "min_pixels", "reasoning_effort", "Interpretab"]:
    for m in list(re.finditer(re.escape(kw), rd))[:3]:
        s = max(0, m.start()-300); print(f"---- [{kw}] ...{rd[s:m.start()+700]}...")
import transformers
pkg = os.path.dirname(transformers.__file__)
for root, _, files in os.walk(os.path.join(pkg, "models")):
    if "inkling" in root:
        for f in files: print("MODFILE", os.path.join(root, f), os.path.getsize(os.path.join(root, f)))
