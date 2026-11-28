"""Probe: locate Inkling-2-Mini in HF cache, dump config + modeling source."""
import os, glob, json, sys

print("HF_HOME =", os.environ.get("HF_HOME"))
print("HF_HUB_OFFLINE =", os.environ.get("HF_HUB_OFFLINE"))
print("TRANSFORMERS_CACHE =", os.environ.get("TRANSFORMERS_CACHE"))

roots = [os.environ.get("HF_HOME"), os.path.expanduser("~/.cache/huggingface"), "/root/.cache/huggingface", "/cache/huggingface"]
seen = set()
for r in roots:
    if not r or r in seen or not os.path.isdir(r):
        continue
    seen.add(r)
    print(f"\n### listing under {r}")
    for dirpath, dirnames, filenames in os.walk(r):
        depth = dirpath[len(r):].count(os.sep)
        if depth > 4:
            dirnames[:] = []
            continue
        for d in dirnames:
            print("  DIR ", os.path.join(dirpath, d))
        for f in filenames:
            print("  FILE", os.path.join(dirpath, f))

print("\n### glob for inkling anywhere plausible")
for pat in ["/root/**/*nkling*", "/cache/**/*nkling*", os.path.expanduser("~/**/*nkling*"), "/models/**/*nkling*", "/data/**/*nkling*"]:
    for m in glob.glob(pat, recursive=True)[:60]:
        print("  ", m)
