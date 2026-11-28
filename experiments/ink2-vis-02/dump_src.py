import inspect, os, sys, glob, importlib
import transformers
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText
from huggingface_hub import snapshot_download
MID = "thinkingmachines/Inkling-2-Mini"
p = snapshot_download(MID, local_files_only=True)
cfg = AutoConfig.from_pretrained(MID, trust_remote_code=True)
proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
from accelerate import init_empty_weights
with init_empty_weights():
    m = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
srcs = set()
for obj in [proc, proc.image_processor, cfg, m, m.model.vision_tower, m.model.language_model,
            m.model.language_model.layers[0].mlp, m.model.language_model.layers[0].mlp.experts]:
    srcs.add(inspect.getsourcefile(type(obj)))
qdir = os.path.dirname(transformers.__file__)
for pat in ["**/*modelopt*.py", "**/*fp4*.py"]:
    srcs.update(glob.glob(qdir + "/" + pat, recursive=True))
out = open("experiments/ink2-vis-02/src_dump.log", "w")
for f in ["README.md", "hf_quant_config.json"]:
    out.write(f"==== {f}\n" + open(os.path.join(p, f)).read()[:8000] + "\n")
for s in sorted(x for x in srcs if x):
    out.write(f"\n\n######## {s}\n" + open(s).read())
out.close(); print("ok", sorted(srcs))
