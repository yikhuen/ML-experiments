import json, importlib, inspect, os, transformers
S="/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/"
cfg=json.load(open(S+"config.json"))
print("quantization_config:", json.dumps(cfg.get("quantization_config"), indent=2)[:1500])
print("\ntransformers:", transformers.__version__, "at", os.path.dirname(transformers.__file__))

from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
print("\ninkling in CONFIG_MAPPING_NAMES:", [k for k in CONFIG_MAPPING_NAMES if "inkling" in k.lower()])

try:
    m = importlib.import_module("transformers.models.inkling2_loop")
    print("module:", m.__file__, os.listdir(os.path.dirname(m.__file__)))
except Exception as e:
    print("import inkling2_loop failed:", type(e).__name__, e)

# search transformers tree for inkling
import subprocess
print("\n--- grep inkling in transformers tree (filenames) ---")
root=os.path.dirname(transformers.__file__)
for dp,dn,fn in os.walk(root):
    for f in fn:
        if "inkling" in f.lower(): print(" ", os.path.join(dp,f))
