"""Forensic diff of base vs abliterated checkpoints.

For every tensor: relative Frobenius norm of (W_base - W_abl). For modified 2-D tensors:
top singular values of the diff (rank check) and the top left/right singular vectors.
If abliteration is W_abl = (I - r r^T) W_base on residual-writing matrices, the diff is
rank-1 with left singular vector = r. Saves the recovered direction(s) to results/.
"""
import glob, json, os, re, time
import torch
from safetensors import safe_open

HUB = "/cache/hf/hub"
BASE = glob.glob(f"{HUB}/models--Qwen--Qwen3.8-27B/snapshots/*")[0]
ABL = glob.glob(f"{HUB}/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/*")[0]
OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)


def key2file(snap):
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    return idx


def main():
    t0 = time.time()
    kb, ka = key2file(BASE), key2file(ABL)
    assert set(kb) == set(ka), (len(kb), len(ka), list(set(kb) ^ set(ka))[:10])
    # group keys by file pair to avoid reopening
    handles = {}

    def get(snap, f, k):
        h = handles.get((snap, f))
        if h is None:
            h = handles[(snap, f)] = safe_open(f"{snap}/{f}", framework="pt", device="cuda")
        return h.get_tensor(k)

    stats, dirs = {}, {}
    keys = sorted(kb)
    print("n tensors", len(keys), "example keys", keys[:3])
    for k in keys:
        wb = get(BASE, kb[k], k).float()
        wa = get(ABL, ka[k], k).float()
        d = wb - wa
        dn = d.norm().item()
        rel = dn / (wb.norm().item() + 1e-12)
        if dn == 0:
            continue
        s = {"shape": list(wb.shape), "rel_diff": rel, "abs_diff": dn}
        if d.ndim == 2:
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            s["top_sv"] = S[:4].tolist()
            s["sv2_over_sv1"] = (S[1] / S[0]).item()
            u = U[:, 0]
            # for an output-side projection, d = r r^T W  -> u = +-r, and r^T W_abl ~ 0
            s["abl_residual_along_u_rel"] = ((u @ wa).norm() / (u @ wb).norm()).item() if wb.shape[0] == 5120 else None
            # input-side check (embedding rows / W (I - r r^T)): right singular vector
            v = Vh[0]
            s["abl_residual_along_v_rel"] = ((wa @ v).norm() / (wb @ v).norm()).item() if wb.shape[1] == 5120 else None
            dirs[k] = {"u": u.cpu(), "v": v.cpu() if wb.shape[1] == 5120 else None}
        stats[k] = s
        print(f"{k:70s} {str(list(wb.shape)):18s} rel={rel:.3e} sv={s.get('top_sv', [])[:2]}", flush=True)
    print("modified tensors:", len(stats), "time", time.time() - t0)

    # compare recovered output-space directions across tensors
    out_dirs = {}
    for k, dv in dirs.items():
        if stats[k]["shape"][0] == 5120:
            out_dirs[k] = dv["u"]
        elif dv["v"] is not None:
            out_dirs[k] = dv["v"]
    names = list(out_dirs)
    if names:
        M = torch.stack([out_dirs[n] for n in names])
        ref = M[0]
        signs = torch.sign(M @ ref)
        M = M * signs[:, None]
        C = M @ M.T
        print("pairwise |cos| min/mean:", C.abs().min().item(), C.abs().mean().item())
        mean_dir = M.mean(0)
        mean_dir = mean_dir / mean_dir.norm()
        cos_to_mean = (M @ mean_dir).tolist()
        json.dump({
            "names": names,
            "cos_to_mean": dict(zip(names, cos_to_mean)),
            "pairwise_cos_min": C.min().item(),
            "mean_direction": mean_dir.tolist(),
            "per_tensor_direction": {n: M[i].tolist() for i, n in enumerate(names)} if C.min().item() < 0.999 else None,
        }, open(f"{OUT}/weight_diff_directions.json", "w"))
    json.dump({"base": BASE, "abl": ABL, "n_tensors": len(keys), "modified": stats},
              open(f"{OUT}/weight_diff_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
