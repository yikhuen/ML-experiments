"""(1) Determine the exact abliteration map  r^T W_abl = c * r^T W_base  (sign and scale of c) and verify that
    W_abl + beta r r^T W_abl,  beta = c^-1 - 1,  reconstructs W_base to bf16 precision.
(2) Blind, weight-only recovery of the abliterated direction from the abliterated checkpoint alone:
    u* = argmin_u  sum_{l in mid} ||u^T W_l||^2 / sum_{l in outer} ||u^T W_l||^2   (generalized eigenproblem),
    with mid = layers 18..51 as stated on the model card, outer = 0..16 and 52..63.
"""
import glob
import json

import torch
from safetensors import safe_open

from common import RESULTS, dump, load_direction, log, vec_to_b64

HUB = "/cache/hf/hub"
SNAP = {k: glob.glob(f"{HUB}/models--{v}/snapshots/*")[0] for k, v in
        {"base": "Qwen--Qwen3.8-27B", "abl": "huihui-ai--Huihui-Qwen3.8-27B-abliterated"}.items()}
IDX = {k: json.load(open(f"{v}/model.safetensors.index.json"))["weight_map"] for k, v in SNAP.items()}
H = {}


def get(which, key):
    f = IDX[which][key]
    if (which, f) not in H:
        H[(which, f)] = safe_open(f"{SNAP[which]}/{f}", framework="pt", device="cuda")
    return H[(which, f)].get_tensor(key).float()


def keys_for(l):
    p = f"model.language_model.layers.{l}."
    attn = p + ("self_attn.o_proj.weight" if (l + 1) % 4 == 0 else "linear_attn.out_proj.weight")
    return [attn, p + "mlp.down_proj.weight"]


r = load_direction("weightdiff").cuda()
out = {"per_matrix": {}}
cs = []
for l in range(17, 52):
    for k in keys_for(l):
        wb, wa = get("base", k), get("abl", k)
        rb, ra = r @ wb, r @ wa
        c = (ra @ rb / (rb @ rb)).item()
        cs.append(c)
        rec = {}
        for name, beta in {"beta=+7/3 (c=+0.3)": 7 / 3, "beta=-13/3 (c=-0.3)": -13 / 3}.items():
            w_rec = (wa + beta * torch.outer(r, ra)).to(torch.bfloat16).float()
            rec[name] = ((w_rec - wb).norm() / wb.norm()).item()
        rec["abl_vs_base_rel"] = ((wa - wb).norm() / wb.norm()).item()
        rec["c"] = c
        out["per_matrix"][k] = rec
c_mean = sum(cs) / len(cs)
out["c_mean"], out["c_min"], out["c_max"] = c_mean, min(cs), max(cs)
out["beta_exact_inverse"] = 1 / c_mean - 1
log("c mean/min/max", c_mean, min(cs), max(cs), "-> beta", 1 / c_mean - 1)
for k in list(out["per_matrix"])[:4]:
    log(k, out["per_matrix"][k])

# ---------------- blind recovery from abliterated weights only
mid, outer = range(18, 52), [*range(0, 17), *range(52, 64)]
A = torch.zeros(5120, 5120, device="cuda", dtype=torch.float64)
B = torch.zeros_like(A)
for l in range(64):
    for k in keys_for(l):
        W = get("abl", k)
        W = W / W.norm()  # normalise each matrix so no single layer dominates
        G = (W @ W.T).double()
        if l in mid:
            A += G
        elif l in outer:
            B += G
A /= len(mid) * 2
B /= len(outer) * 2
# generalized eigenproblem A u = lam B u via Cholesky whitening
L = torch.linalg.cholesky(B)
Li = torch.linalg.inv(L)
M = Li @ A @ Li.T
lam, V = torch.linalg.eigh(M)
U = Li.T @ V  # generalized eigenvectors (columns)
u0 = U[:, 0] / U[:, 0].norm()
cos = (u0.float() @ r).item()
log("blind lambda (smallest 5)", lam[:5].tolist(), "cos(u*, r_w) =", cos)
out["blind"] = {"lambda_smallest": lam[:8].tolist(), "lambda_median": lam[2560].item(),
                "cos_with_weightdiff": cos,
                "cos_next_eigvecs": [((U[:, i] / U[:, i].norm()).float() @ r).item() for i in range(1, 5)]}
u0 = u0.float() * (1 if cos > 0 else -1)  # sign is unidentifiable from weights; align for reporting only
dump(out, "verify_and_blind.json")
dump({"directions": {"blind_eig": {"b64": vec_to_b64(u0), "cos_rw": abs(cos)}}}, "directions_blind.json")
