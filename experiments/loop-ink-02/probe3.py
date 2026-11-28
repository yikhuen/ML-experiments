import json
S="/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/"
print("="*30, "config.json")
cfg=json.load(open(S+"config.json")); print(json.dumps(cfg, indent=2))
print("="*30, "generation_config.json")
print(open(S+"generation_config.json").read())
print("="*30, "search config for loop-ish keys")
def walk(o, path=""):
    if isinstance(o, dict):
        for k,v in o.items():
            if any(t in k.lower() for t in ("loop","recur","pass","gate","core","depth","iter","block")):
                print(f"  HIT {path}.{k} = {v!r}"[:300])
            walk(v, path+"."+k)
    elif isinstance(o, list):
        for i,v in enumerate(o): walk(v, f"{path}[{i}]")
walk(cfg)
print("(end key search)")
