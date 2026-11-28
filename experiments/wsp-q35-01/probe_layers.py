"""Board-state decodability per layer at the answer positions + oracle upper bound for the readout stage."""

import json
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
print(tok.tokenize("7: .##.##\n8: ###..#\n9: ##..##\n0: ......\n1: ..#...\n"))
DIG = [tok.convert_tokens_to_ids(str(d)) for d in W.DIGITS]
Wd = model.lm_head.weight[DIG].float().cpu()
states = [W.label_state(s) for s in W.gen_states(et.DEV_SEEDS, n_rollouts=48)]
seqs = W.build_sequences(tok, states)
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
F = W.capture(model, seqs, layers=LAYERS)
print(f"t={time.time()-t0:.0f}s", flush=True)
is_tr = torch.tensor([states[s["state"]]["seed"] <= 5 for s in seqs])


def feats_of(st):
    g = st["game"]
    H = []
    for c in range(6):
        h = 0
        for r in range(10):
            if g.board[r][c]:
                h = 10 - r
                break
        H.append(float(h))
    cells = [float(g.board[r][c]) for r in range(10) for c in range(6)]
    return H, cells


HC = [feats_of(states[s["state"]]) for s in seqs]
Ht = torch.tensor([h for h, _ in HC])
Ct = torch.tensor([c for _, c in HC])
out = {}
for L in LAYERS:
    X = F[f"res{L}"][:, 3].float()
    for lam in (1e-3,):
        P = W.ridge(X[is_tr], torch.cat([Ht, Ct], 1)[is_tr], torch.ones(int(is_tr.sum())), lam).cpu()
        Yh = X[~is_tr] @ P.T
        hh, ch = Yh[:, :6], Yh[:, 6:]
        mae = float((hh - Ht[~is_tr]).abs().mean())
        exact = float((hh.round() == Ht[~is_tr]).all(1).float().mean())
        cell_acc = float(((ch > 0.5).float() == Ct[~is_tr]).float().mean())
        out[f"res{L}"] = {"height_mae": round(mae, 3), "all6_heights_exact": round(exact, 3), "cell_acc": round(cell_acc, 4)}
        print(L, out[f"res{L}"], flush=True)

# Oracle: random SwiGLU features on TRUE (heights, rows, piece, next, rot) -> how good can the readout stage be?
seq_by = {(s["state"], s["rot"]): i for i, s in enumerate(seqs)}


def lowdim(i, p):
    s = seqs[i]; st = states[s["state"]]; g = st["game"]
    H = (Ht[i] / 10).tolist()
    rows = [sum(g.board[r]) / 6 for r in range(10)]
    pc = [float(et.PIECE_NAMES[k] == st["piece"]) for k in range(7)]
    nx = [float(et.PIECE_NAMES[k] == g.queue[g.step_idx + 1]) for k in range(7)]
    rot = [float(p == 3 and s["rot"] == k) for k in range(4)]
    return H + rows + pc + nx + rot + [float(p == 1), float(p == 3), 1.0]


Zt = torch.tensor([[lowdim(i, p) for p in range(5)] for i in range(len(seqs))])
Zbase = F["final"] @ Wd.T
te_states = sorted({s["state"] for i, s in enumerate(seqs) if not is_tr[i]})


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


gen = torch.Generator().manual_seed(0)
for k in (4096, 16384):
    for a in (2.0, 5.0):
        G = torch.randn(k, 37, generator=gen) * a / 37 ** 0.5
        U = torch.randn(k, 37, generator=gen) / 37 ** 0.5
        Phi = Fn.silu(Zt @ G.T) * (Zt @ U.T)
        X, T, Wt, kind = W.design(states, seqs, Phi, beta=0.5, keep_w=0.0)
        Xs = torch.stack(X).float()
        Zr = torch.stack([Zbase[i, 3 if kd == "col" else 1] for kd, i in kind])
        Y = torch.stack([t - (z - z.mean()) for t, z in zip(T, Zr)])
        trk = torch.tensor([bool(is_tr[i]) for _, i in kind])
        for lam in (1e-5, 1e-4, 1e-3):
            D = W.ridge(Xs[trk], Y[trk], torch.tensor(Wt)[trk], lam).cpu()
            key = f"oracle_rf k={k} a={a} lam={lam}"
            out[key] = offline_eval(lambda i, p, D=D: Phi[i, p] @ D.T, te_states)
            print(key, out[key], flush=True)
json.dump(out, open("probe_layers.json", "w"), indent=1)
print(f"done t={time.time()-t0:.0f}s")
