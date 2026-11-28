"""Does base Qwen3.5-9B carry ANY latent board-conditional move signal?

This is the crux for weight-space programming: algebraic weight edits (rank-k
patches, SVD edits, neuron/head patching, steering folded into weights) can
re-weight and amplify computation the network already performs. They cannot
install a new multi-step algorithm. So the question is whether the base model's
move distribution contains board-dependent signal that an edit could amplify.

Extracts the model's FULL factorised move policy per state by teacher forcing:
    p(rot)      from logits at  "<prompt>R"
    p(col|rot)  from logits at  "<prompt>R{rot}C"
then measures agreement with a 2-ply oracle, rank correlation against oracle
move quality, and sensitivity of the policy to the board content itself.

All analysis uses DEV seeds 0..7 only -- test seeds 100..115 stay held out.

Run: python scripts/run_gpu.py --gpu h100 --cmd "cd experiments/wsp-q35-03 && python probe_02_policy.py"
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as ET
from analyze_oracle import policy_oracle, score_board

N_STATES_PER_SEED = 10


# ------------------------------------------------------------------ state collection
def collect_states() -> list[dict]:
    """Roll out the 2-ply oracle on dev seeds to gather diverse, non-degenerate boards."""
    states = []
    for seed in ET.DEV_SEEDS:
        g = ET.MiniTetris(seed)
        k = 0
        while not g.game_over and k < N_STATES_PER_SEED:
            states.append(
                {
                    "seed": seed,
                    "step": g.step_idx,
                    "prompt": g.render_prompt(),
                    "piece": g.queue[g.step_idx],
                    "board": [r[:] for r in g.board],
                    "legal": list(g.legal_moves(g.queue[g.step_idx])),
                }
            )
            mv = policy_oracle(g, 2)
            if mv is None:
                break
            g.apply_move(*mv)
            k += 1
    return states


def oracle_scores(state: dict) -> dict[tuple[int, int], float]:
    """Static 1-ply oracle value of every move in legal_moves (colliding -> -inf)."""
    g = ET.MiniTetris(state["seed"])
    g.board = [r[:] for r in state["board"]]
    out = {}
    for mv in state["legal"]:
        nb, cl = g.simulate_drop(state["piece"], mv[0], mv[1])
        out[mv] = float("-inf") if nb is None else score_board(nb, cl)
    return out


# ------------------------------------------------------------------ model policy
class PolicyReader:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.device = next(model.parameters()).device
        self.digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(6)]
        self.R_id = tok.encode("R", add_special_tokens=False)[0]
        self.C_id = tok.encode("C", add_special_tokens=False)[0]

    def _tmpl(self, prompt: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    @torch.no_grad()
    def _last_logits(self, text: str) -> torch.Tensor:
        ids = self.tok(text, return_tensors="pt").to(self.device)
        return self.model(**ids).logits[0, -1].float()

    @torch.no_grad()
    def policy(self, prompt: str, n_rot: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (p_rot[n_rot], p_col[n_rot,6]) as log-probs over digit tokens."""
        base = self._tmpl(prompt)
        lg = self._last_logits(base + "R")
        p_rot = torch.log_softmax(lg[self.digit_ids], dim=-1)[:n_rot]
        p_col = torch.zeros(n_rot, 6)
        for r in range(n_rot):
            lg2 = self._last_logits(base + f"R{r}C")
            p_col[r] = torch.log_softmax(lg2[self.digit_ids], dim=-1)
        return p_rot, p_col


# ------------------------------------------------------------------ stats helpers
def spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 3:
        return float("nan")

    def rank(x):
        order = sorted(range(n), key=lambda i: x[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((ra[i] - ma) ** 2 for i in range(n)) ** 0.5
    db = sum((rb[i] - mb) ** 2 for i in range(n)) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else float("nan")


def perm_board_prompt(state: dict, mode: str) -> str:
    """Re-render the prompt with a corrupted board (same piece / same legal-move list)."""
    g = ET.MiniTetris(state["seed"])
    b = [r[:] for r in state["board"]]
    if mode == "vflip":
        # flip only the stack region so the legal-move list is unchanged
        b = b[::-1]
    elif mode == "hflip":
        b = [r[::-1] for r in b]
    elif mode == "empty":
        b = [[0] * ET.BOARD_W for _ in range(ET.BOARD_H)]
    g.board = b
    g.queue = list(ET.MiniTetris(state["seed"]).queue)
    g.step_idx = state["step"]
    return g.render_prompt()


def main() -> None:
    tok = AutoTokenizer.from_pretrained(ET.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(ET.MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    pr = PolicyReader(model, tok)

    states = collect_states()
    print(f"collected {len(states)} dev states from seeds {ET.DEV_SEEDS}\n")

    agree = 0
    pct_list, sp_list, chance_list = [], [], []
    collide_model, collide_chance = 0, 0.0
    top3_pct, tv_vflip, tv_hflip, tv_empty = [], [], [], []
    argmax_moves = []
    rows = []

    for i, st in enumerate(states):
        n_rot = len(ET.SHAPES[st["piece"]])
        p_rot, p_col = pr.policy(st["prompt"], n_rot)
        osc = oracle_scores(st)
        legal = st["legal"]

        # joint log-prob of each legal move under the factorised model policy
        lp = {mv: float(p_rot[mv[0]] + p_col[mv[0], mv[1]]) for mv in legal}
        model_mv = max(lp, key=lp.get)
        argmax_moves.append(model_mv)

        finite = [mv for mv in legal if osc[mv] > float("-inf")]
        best_mv = max(osc, key=osc.get)
        agree += int(model_mv == best_mv)
        chance_list.append(1.0 / len(legal))

        # oracle-score percentile of the model's pick among legal moves (1.0 = best)
        if len(finite) >= 2:
            vals = sorted(osc[mv] for mv in finite)
            v = osc[model_mv]
            pct = (sum(1 for x in vals if x < v) / (len(vals) - 1)) if v > float("-inf") else 0.0
            pct_list.append(pct)
            sp_list.append(spearman([lp[mv] for mv in finite], [osc[mv] for mv in finite]))
            top3 = sorted(legal, key=lambda m: -lp[m])[:3]
            bv = max(osc[m] for m in top3)
            top3_pct.append(sum(1 for x in vals if x < bv) / (len(vals) - 1) if bv > float("-inf") else 0.0)

        # does the model avoid spawn-colliding moves better than chance?
        collide_model += int(osc[model_mv] == float("-inf"))
        collide_chance += sum(1 for mv in legal if osc[mv] == float("-inf")) / len(legal)

        # board sensitivity: TV distance of the policy under board corruptions
        flat = torch.tensor([lp[mv] for mv in legal]).exp()
        flat = flat / flat.sum()
        for mode, acc in (("vflip", tv_vflip), ("hflip", tv_hflip), ("empty", tv_empty)):
            p2r, p2c = pr.policy(perm_board_prompt(st, mode), n_rot)
            lp2 = {mv: float(p2r[mv[0]] + p2c[mv[0], mv[1]]) for mv in legal}
            f2 = torch.tensor([lp2[mv] for mv in legal]).exp()
            f2 = f2 / f2.sum()
            acc.append(0.5 * float((flat - f2).abs().sum()))

        rows.append(
            {
                "seed": st["seed"], "step": st["step"], "piece": st["piece"],
                "n_legal": len(legal), "model": list(model_mv), "oracle": list(best_mv),
                "model_pct": round(pct_list[-1], 3) if pct_list else None,
                "model_collides": osc[model_mv] == float("-inf"),
            }
        )
        if i < 12:
            print(
                f"  seed{st['seed']} step{st['step']:2d} {st['piece']} nlegal={len(legal):2d} "
                f"model=R{model_mv[0]}C{model_mv[1]} oracle=R{best_mv[0]}C{best_mv[1]} "
                f"pct={rows[-1]['model_pct']} collide={rows[-1]['model_collides']}"
            )

    n = len(states)
    mean = lambda x: sum(x) / max(len(x), 1)  # noqa: E731
    sp_clean = [s for s in sp_list if s == s]
    from collections import Counter

    res = {
        "n_states": n,
        "top1_agreement_with_oracle": round(agree / n, 4),
        "top1_agreement_chance": round(mean(chance_list), 4),
        "mean_oracle_percentile_of_model_pick": round(mean(pct_list), 4),
        "mean_oracle_percentile_chance": 0.5,
        "mean_spearman_modelLP_vs_oracleScore": round(mean(sp_clean), 4),
        "best_of_model_top3_oracle_percentile": round(mean(top3_pct), 4),
        "model_picks_colliding_move_rate": round(collide_model / n, 4),
        "chance_colliding_rate": round(collide_chance / n, 4),
        "policy_TV_distance_board_vflip": round(mean(tv_vflip), 4),
        "policy_TV_distance_board_hflip": round(mean(tv_hflip), 4),
        "policy_TV_distance_board_emptied": round(mean(tv_empty), 4),
        "model_argmax_move_distribution": {f"R{r}C{c}": v for (r, c), v in Counter(argmax_moves).most_common()},
        "distinct_argmax_moves": len(set(argmax_moves)),
    }
    print("\n=== RESULTS ===")
    print(json.dumps(res, indent=2))
    Path("probe_02_results.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
