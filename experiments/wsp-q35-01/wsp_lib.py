"""Shared helpers: dev-seed state generation, teacher targets, forward-pass feature capture, ridge solves.

Everything here is forward-only (torch.no_grad / closed-form linear algebra). Only DEV seeds 0..7 are used.
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch

import eval_tetris as et
import teacher

DIGITS = list(range(6))  # digit tokens '0'..'5' are the only ones ever needed for rot/col


def clone_game(g):
    n = et.MiniTetris.__new__(et.MiniTetris)
    n.board = [row[:] for row in g.board]
    n.queue = g.queue
    n.step_idx = g.step_idx
    n.lines_cleared = g.lines_cleared
    n.moves_survived = g.moves_survived
    n.game_over = g.game_over
    return n


def gen_states(seeds, n_rollouts=24, eps_list=(0.0, 0.1, 0.2, 0.3, 0.5, 0.8), rng_seed=1234, extra_games=()):
    """Teacher rollouts with epsilon-random moves on dev seeds -> deduplicated list of states."""
    rng = random.Random(rng_seed)
    seen = set()
    states = []

    def add(seed, g):
        key = (seed, g.step_idx, tuple(map(tuple, g.board)))
        if key in seen:
            return
        seen.add(key)
        states.append({"seed": seed, "game": clone_game(g)})

    for s in seeds:
        for k in range(n_rollouts):
            eps = eps_list[k % len(eps_list)]
            g = et.MiniTetris(s)
            while not g.game_over:
                add(s, g)
                cur = g.queue[g.step_idx]
                if rng.random() < eps:
                    mv = rng.choice(g.legal_moves(cur))
                else:
                    mv = teacher.best_move(g)
                g.apply_move(*mv)
    for seed, g in extra_games:
        add(seed, g)
    return states


def chat_text(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def label_state(st):
    """Attach teacher move values + per-rotation and per-(rotation) column value vectors over digits 0..5."""
    g = st["game"]
    piece = g.queue[g.step_idx]
    vals = teacher.move_values(g)
    nrot = len(et.SHAPES[piece])
    rot_v = [None] * 6
    col_v = {}
    for r in range(nrot):
        cv = [None] * 6
        for (rr, c), v in vals.items():
            if rr == r:
                cv[c] = v
        col_v[r] = cv
        rot_v[r] = max(v for v in cv if v is not None)
    st.update(piece=piece, vals=vals, rot_v=rot_v, col_v=col_v, nrot=nrot)
    return st


def values_to_target(v, beta=0.5, L=6.0):
    """Teacher values (None = invalid digit) -> centered target logit-offset vector over 6 digits."""
    vmax = max(x for x in v if x is not None)
    t = torch.tensor([(-L if x is None else max(-L, beta * (x - vmax))) for x in v], dtype=torch.float32)
    return t - t.mean()


def build_sequences(tok, states):
    """One sequence per (state, legal rotation): chat template + 'R{r}C{c*}' with c* = teacher col for r.

    Returns list of dicts with token ids and relative positions:
      p_R   : position predicting 'R'           (keep)
      p_rot : position predicting rot digit      (target; only recorded for r==first rotation)
      p_C   : position predicting 'C'           (keep)
      p_col : position predicting col digit      (target)
      p_end : position predicting <|im_end|>     (keep)
    """
    seqs = []
    for si, st in enumerate(states):
        base = tok(chat_text(tok, st["game"].render_prompt()), add_special_tokens=False)["input_ids"]
        for r in range(st["nrot"]):
            cv = st["col_v"][r]
            cbest = max((c for c in range(6) if cv[c] is not None), key=lambda c: cv[c])
            ids = base + tok(f"R{r}C{cbest}", add_special_tokens=False)["input_ids"]
            assert len(ids) == len(base) + 4
            n = len(ids)
            seqs.append({"state": si, "rot": r, "ids": ids, "pos": [n - 5, n - 4, n - 3, n - 2, n - 1]})
    return seqs


@torch.no_grad()
def capture(model, seqs, layers=(), mlp_int_layer=None, mlp_in_layer=None, batch_size=32, device="cuda"):
    """Forward pass (no grad). Returns dict of feature tensors [n_seq, 5, d] at the 5 recorded positions:
    'final' = lm_head input (post final norm); 'res{L}' = residual after layer L; 'mlp{L}' = down_proj input.
    Sequences are batched by exact length (no padding -> exact for the linear-attention layers)."""
    feats = defaultdict(lambda: [None] * len(seqs))
    hooks = []
    store = {}
    if mlp_int_layer is not None:
        mod = model.model.layers[mlp_int_layer].mlp.down_proj
        hooks.append(mod.register_forward_pre_hook(lambda m, a: store.__setitem__("mlp", a[0])))
    if mlp_in_layer is not None:
        mod = model.model.layers[mlp_in_layer].mlp
        hooks.append(mod.register_forward_pre_hook(lambda m, a: store.__setitem__("mlpin", a[0])))
    if mlp_in_layer is not None or mlp_int_layer is not None:
        # residual stream entering the final norm (= lm_head input before RMSNorm), for exact 1/rms folding
        hooks.append(model.model.norm.register_forward_pre_hook(lambda m, a: store.__setitem__("prenorm", a[0])))
    groups = defaultdict(list)
    for i, s in enumerate(seqs):
        groups[len(s["ids"])].append(i)
    try:
        for n, idxs in groups.items():
            for b in range(0, len(idxs), batch_size):
                bi = idxs[b : b + batch_size]
                ids = torch.tensor([seqs[i]["ids"] for i in bi], device=device)
                out = model.model(input_ids=ids, output_hidden_states=bool(layers), use_cache=False)
                pos = torch.tensor(seqs[bi[0]]["pos"], device=device)
                fin = out.last_hidden_state[:, pos].float().cpu()
                for j, i in enumerate(bi):
                    feats["final"][i] = fin[j]
                for L in layers:
                    h = out.hidden_states[L + 1][:, pos].float().cpu()
                    for j, i in enumerate(bi):
                        feats[f"res{L}"][i] = h[j]
                if mlp_in_layer is not None:
                    h = store["mlpin"][:, pos].float().cpu()
                    for j, i in enumerate(bi):
                        feats[f"mlpin{mlp_in_layer}"][i] = h[j]
                if "prenorm" in store:
                    h = store["prenorm"][:, pos].float().cpu()
                    for j, i in enumerate(bi):
                        feats["prenorm"][i] = h[j]
                if mlp_int_layer is not None:
                    h = store["mlp"][:, pos].float().cpu()
                    for j, i in enumerate(bi):
                        feats[f"mlp{mlp_int_layer}"][i] = h[j]
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.stack(v) for k, v in feats.items()}


def design(states, seqs, F, beta=0.5, L=6.0, keep_w=1.0, rot_w=1.0):
    """Build (X, Y_target, w, meta) where Y_target is the desired centered digit-logit vector at each row.
    F: [n_seq, 5, d]. Rows: rot-decision (once per state), col-decision (per seq), keep rows (Y=None -> 0 delta)."""
    X, T, W, kind = [], [], [], []
    first_seq = {}
    for i, s in enumerate(seqs):
        first_seq.setdefault(s["state"], i)
    for i, s in enumerate(seqs):
        st = states[s["state"]]
        if max(v for v in st["vals"].values()) <= teacher.DEAD / 2:
            continue  # unwinnable state: every move tops out
        X.append(F[i, 3]); T.append(values_to_target(st["col_v"][s["rot"]], beta, L)); W.append(1.0); kind.append(("col", i))
        if first_seq[s["state"]] == i:
            X.append(F[i, 1]); T.append(values_to_target(st["rot_v"], beta, L)); W.append(rot_w); kind.append(("rot", i))
            if keep_w > 0:
                for p in (0, 2, 4):
                    X.append(F[i, p]); T.append(None); W.append(keep_w); kind.append(("keep", i))
    return X, T, W, kind


@torch.no_grad()
def ridge(X, Y, w, lam, device="cuda"):
    """Weighted ridge: argmin_D sum_i w_i ||x_i D^T - y_i||^2 + lam ||D||^2  ->  D [k, d]. Closed form."""
    X = X.to(device, torch.float64)
    Y = Y.to(device, torch.float64)
    w = w.to(device, torch.float64)
    Xw = X * w[:, None]
    A = X.T @ Xw
    A += lam * torch.eye(A.shape[0], device=device, dtype=torch.float64) * (A.diagonal().mean())
    B = Xw.T @ Y
    return torch.linalg.solve(A, B).T.float()


@torch.no_grad()
def fit_digit_delta(states, seqs, F, Wd0, lam, beta=0.5, L=6.0, keep_w=1.0, rot_w=1.0):
    """Closed-form ridge for the lm_head digit-row delta D [6, d] so that (Wd0 + D) h gives teacher-shaped
    centered digit logits at decision positions and leaves digit logits unchanged at the other answer positions."""
    X, T, Wt, kind = design(states, seqs, F, beta=beta, L=L, keep_w=keep_w, rot_w=rot_w)
    Xs = torch.stack(X).float()
    Z = Xs @ Wd0.T
    Y = torch.stack([torch.zeros(6) if t is None else t - (z - z.mean()) for t, z in zip(T, Z)])
    return ridge(Xs, Y, torch.tensor(Wt), lam).cpu()


@torch.no_grad()
def model_rollout_states(model, tok, seeds, eps_list=(0.0, 0.15, 0.3), rng_seed=99):
    """DAgger roll-in: play greedy-decoded model moves (with eps-random exploration) on dev seeds, return visited states."""
    rng = random.Random(rng_seed)
    device = next(model.parameters()).device
    states = []
    for s in seeds:
        for eps in eps_list:
            g = et.MiniTetris(s)
            while not g.game_over:
                states.append({"seed": s, "game": clone_game(g)})
                cur = g.queue[g.step_idx]
                if rng.random() < eps:
                    mv = rng.choice(g.legal_moves(cur))
                else:
                    inputs = tok(chat_text(tok, g.render_prompt()), return_tensors="pt").to(device)
                    o = model.generate(**inputs, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
                    mv = et.parse_move(tok.decode(o[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                    if mv is None or mv not in g.legal_moves(cur):
                        break
                if not g.apply_move(*mv):
                    break
    return states
