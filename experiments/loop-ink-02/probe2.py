import os, json, glob
root = "/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini"
for dirpath, dirnames, filenames in os.walk(root):
    for f in filenames:
        p = os.path.join(dirpath, f)
        try:
            st = os.stat(p)
            sz = st.st_size
        except OSError as e:
            sz = f"ERR {e}"
        link = ""
        if os.path.islink(p):
            link = " -> " + os.readlink(p)
        print(f"{sz!s:>14}  {p}{link}")
print("\n=== snapshot files resolved ===")
for p in glob.glob(root + "/snapshots/*/*"):
    print(p, "->", os.path.realpath(p), os.path.getsize(os.path.realpath(p)) if os.path.exists(os.path.realpath(p)) else "MISSING")
