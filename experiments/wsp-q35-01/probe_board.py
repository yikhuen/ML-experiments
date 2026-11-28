"""(1) Is the board state linearly decodable at the answer positions?  (2) Offline test of the
decode -> random-feature SwiGLU neurons -> ridge readout pipeline.  Fit on dev seeds 0..5, validate on 6..7."""

import json
import sys
import time

import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as et
import teacher
import wsp_lib as W

t0 = time.time()
tok = AutoTokenizer.from_pretrained(et.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(et.MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
DIG = [tok.convert_tokens_to_ids(str(d)) for d in W.DIGITS]
Wd = model.lm_head.weight[DIG].float().cpu()
states = [W.label_state(s) for s in W.gen_states(et.DEV_SEEDS, n_rollouts=48)]
seqs = W.build_sequences(tok, states)
F = W.capture(model, seqs, mlp_in_layer=31)
print(f"states={len(states)} seqs={len(seqs)} feats={list(F)} t={time.time()-t0:.0f}s", flush=True)
XF, XM, XP = F["final"], F["mlpin31"], F["prenorm"]
rms = XP.pow(2).mean(-1).sqrt()  # [n_seq, 5]
gain = (XF / (XP / rms[..., None])).median(dim=0).values.median(dim=0).values  # effective final-norm gain
print("final-norm gain stats", float(gain.mean()), float(gain.std()), "rms mean", float(rms.mean()), float(rms.std()))
seq_by = {(s["state"], s["rot"]): i for i, s in enumerate(seqs)}
is_tr = torch.tensor([states[s["state"]]["seed"] <= 5 for s in seqs])


def board_targets(i, p):
    s = seqs[i]
    st = states[s["state"]]
    g = st["game"]
    H = []
    for c in range(6):
        h = 0
        for r in range(10):
            if g.board[r][c]:
                h = 10 - r
                break
        H.append(h / 10)
    rows = [sum(g.board[r]) / 6 for r in range(10)]
    pc = [float(et.PIECE_NAMES[k] == st["piece"]) for k in range(7)]
    nx = [float(et.PIECE_NAMES[k] == g.queue[g.step_idx + 1]) for k in range(7)]
    rot = [float(p == 3 and s["rot"] == k) for k in range(4)]
    flags = [float(p == 1), float(p == 3), 1.0]
    return H + rows + pc + nx + rot + flags


GROUPS = {"heights": (0, 6), "rows": (6, 16), "piece": (16, 23), "next": (23, 30), "rot": (30, 34), "flags": (34, 37)}
rows_idx = [(i, p) for i in range(len(seqs)) for p in (0, 1, 2, 3, 4)]
Ztrue = torch.tensor([board_targets(i, p) for i, p in rows_idx])
Xall = torch.stack([XM[i, p] for i, p in rows_idx]).float()
tr = torch.tensor([bool(is_tr[i]) for i, _ in rows_idx])
dec_mask = torch.tensor([p in (1, 3) for _, p in rows_idx])
out = {}
for lam in (1e-3, 1e-2):
    P = W.ridge(Xall[tr], Ztrue[tr], torch.ones(int(tr.sum())), lam).cpu()  # [37, 4096]
    Zhat = Xall @ P.T
    te = (~tr) & dec_mask
    rep = {}
    for g, (a, b) in GROUPS.items():
        y, yh = Ztrue[te, a:b], Zhat[te, a:b]
        r2 = 1 - ((y - yh) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
        rep[g] = round(float(r2), 3)
        if g in ("piece", "next", "rot"):
            m = y.sum(1) > 0
            rep[g + "_acc"] = round(float((y[m].argmax(1) == yh[m].argmax(1)).float().mean()), 3)
    rep["height_mae_cells"] = round(float((Ztrue[te, :6] - Zhat[te, :6]).abs().mean() * 10), 3)
    out[f"decode_lam={lam}"] = rep
    print("decode", lam, rep, flush=True)

# ---------- offline pipeline: decode -> random SwiGLU features -> ridge to digit targets ----------
P = W.ridge(Xall[tr], Ztrue[tr], torch.ones(int(tr.sum())), 1e-3).cpu()
Zh = torch.einsum("npd,kd->npk", XM.float(), P)  # [n_seq, 5, 37] decoded low-dim state at every answer position
Zbase = XF @ Wd.T


def offline_eval(delta_fn, which):
    best = fatal = n = 0
    regret = 0.0
    for si in which:
        st = states[si]
        vmax = max(st["vals"].values())
        if vmax <= teacher.DEAD / 2:
            continue
        n += 1
        i0 = seq_by[(si, 0)]
        r = int((Zbase[i0, 1] + delta_fn(i0, 1)).argmax())
        if r >= st["nrot"]:
            fatal += 1; regret += 30; continue
        i = seq_by[(si, r)]
        c = int((Zbase[i, 3] + delta_fn(i, 3)).argmax())
        v = st["vals"].get((r, c))
        if v is None or v <= teacher.DEAD / 2:
            fatal += 1; regret += 30; continue
        best += int(abs(v - vmax) < 1e-9)
        regret += min(30.0, vmax - v)
    return {"best": round(best / n, 3), "fatal": round(fatal / n, 3), "regret": round(regret / n, 2)}


te_states = sorted({s["state"] for i, s in enumerate(seqs) if not is_tr[i]})
tr_states = sorted({s["state"] for i, s in enumerate(seqs) if is_tr[i]})
gen = torch.Generator().manual_seed(0)
for k in (2048, 8192):
    for a in (1.0, 3.0):
        G = torch.randn(k, 37, generator=gen) * a / 37 ** 0.5
        U = torch.randn(k, 37, generator=gen) / 37 ** 0.5
        Phi = Fn.silu(Zh @ G.T) * (Zh @ U.T) / rms[..., None]  # [n_seq, 5, k]  (1/rms: exact final-norm scaling)
        for use_lin in (False, True):
            feats = torch.cat([Phi, XF], -1) if use_lin else Phi
            X, T, Wt, kind = W.design(states, seqs, feats, beta=0.5)
            Xs = torch.stack(X).float()
            Zr = torch.stack([Zbase[i, {"col": 3, "rot": 1}.get(kd, 0 if kd == "keep" else 0)] for kd, i in kind])
            Y = torch.stack([torch.zeros(6) if t is None else t - (z - z.mean()) for t, z in zip(T, Zr)])
            trk = torch.tensor([bool(is_tr[i]) for _, i in kind])
            for lam in (1e-4, 1e-3, 1e-2):
                D = W.ridge(Xs[trk], Y[trk], torch.tensor(Wt)[trk], lam).cpu()
                fn = lambda i, p, D=D, feats=feats: feats[i, p].float() @ D.T  # noqa: E731
                key = f"rf k={k} a={a} lin={use_lin} lam={lam}"
                out[key] = {"test": offline_eval(fn, te_states), "train": offline_eval(fn, tr_states)}
                print(key, out[key], f"t={time.time()-t0:.0f}s", flush=True)
json.dump(out, open("probe_board.json", "w"), indent=1)
