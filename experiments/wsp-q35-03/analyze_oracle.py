"""Pure-game analysis of the Tetris benchmark: headroom, policy ceilings, move stats.

No model / no GPU needed. Imports the EXACT MiniTetris logic from the read-only
harness (stubbing torch/transformers so it runs on a CPU-only box) and replays the
benchmark under reference policies, reproducing `evaluate_model`'s metric formula.

Purpose: establish (a) the composite-score ceiling, (b) what a board-blind constant
policy scores, so model deltas can be interpreted honestly.

Run:  python experiments/wsp-q35-03/analyze_oracle.py
"""

from __future__ import annotations

import random
import sys
import types
from pathlib import Path

# --- stub torch/transformers so eval_tetris imports on a CPU-only machine ---
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        t = types.ModuleType("torch")
        t.bfloat16 = "bfloat16"

        class _NoGrad:
            def __call__(self, fn):
                return fn

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        t.no_grad = _NoGrad
        sys.modules["torch"] = t
        tr = types.ModuleType("transformers")
        tr.AutoModelForCausalLM = None
        tr.AutoTokenizer = None
        sys.modules["transformers"] = tr

sys.path.insert(0, str(Path(__file__).parent))
import eval_tetris as ET  # noqa: E402


# ---------------------------------------------------------------- board features
def board_features(board: list[list[int]]) -> dict:
    H, W = ET.BOARD_H, ET.BOARD_W
    heights = [0] * W
    for c in range(W):
        for r in range(H):
            if board[r][c]:
                heights[c] = H - r
                break
    holes = 0
    for c in range(W):
        seen = False
        for r in range(H):
            if board[r][c]:
                seen = True
            elif seen:
                holes += 1
    bump = sum(abs(heights[c] - heights[c + 1]) for c in range(W - 1))
    row_trans = 0
    for r in range(H):
        prev = 1
        for c in range(W):
            if board[r][c] != prev:
                row_trans += 1
            prev = board[r][c]
        if prev != 1:
            row_trans += 1
    col_trans = 0
    for c in range(W):
        prev = 1
        for r in range(H):
            if board[r][c] != prev:
                col_trans += 1
            prev = board[r][c]
        if prev != 1:
            col_trans += 1
    wells = 0
    for c in range(W):
        left = heights[c - 1] if c > 0 else H
        right = heights[c + 1] if c < W - 1 else H
        d = min(left, right) - heights[c]
        if d > 0:
            wells += d * (d + 1) // 2
    return {
        "heights": heights,
        "max_h": max(heights),
        "agg_h": sum(heights),
        "holes": holes,
        "bump": bump,
        "row_trans": row_trans,
        "col_trans": col_trans,
        "wells": wells,
    }


def score_board(board: list[list[int]], cleared: int) -> float:
    """Dellacherie/El-Tetris-style static evaluation (higher = better)."""
    f = board_features(board)
    return (
        3.5 * cleared
        - 7.9 * f["holes"]
        - 3.2 * f["row_trans"]
        - 9.3 * f["col_trans"]
        - 3.4 * f["wells"]
        - 0.6 * f["agg_h"]
    )


# ---------------------------------------------------------------- policies
def _sim(game: ET.MiniTetris, piece: str, rot: int, col: int):
    return game.simulate_drop(piece, rot, col)


def policy_oracle(game: ET.MiniTetris, ply: int = 2):
    """Greedy 1- or 2-ply search over legal moves using score_board."""
    cur = game.queue[game.step_idx]
    nxt = game.queue[game.step_idx + 1]
    best, best_s = None, -1e18
    for rot, col in game.legal_moves(cur):
        nb, cl = _sim(game, cur, rot, col)
        if nb is None:
            continue
        s = score_board(nb, cl)
        if ply >= 2:
            # best follow-up with the known next piece
            saved = game.board
            game.board = nb
            s2 = -1e18
            for r2, c2 in game.legal_moves(nxt):
                nb2, cl2 = _sim(game, nxt, r2, c2)
                if nb2 is None:
                    continue
                s2 = max(s2, score_board(nb2, cl2))
            game.board = saved
            if s2 > -1e17:
                s = s + 0.85 * s2
            else:
                s -= 60.0  # next piece would have nowhere legal -> penalise
        if s > best_s:
            best_s, best = s, (rot, col)
    return best


def policy_const(tok: tuple[int, int]):
    def f(game: ET.MiniTetris):
        return tok

    return f


def policy_first_legal(game: ET.MiniTetris):
    lm = game.legal_moves(game.queue[game.step_idx])
    return lm[0] if lm else None


def make_policy_random(seed: int):
    rng = random.Random(seed)

    def f(game: ET.MiniTetris):
        lm = game.legal_moves(game.queue[game.step_idx])
        return rng.choice(lm) if lm else None

    return f


# ---------------------------------------------------------------- evaluation
def evaluate_policy(policy, seeds: list[int]) -> dict:
    """Faithful re-implementation of ET.evaluate_model's bookkeeping."""
    total_lines = total_moves = total_holes = valid_calls = total_calls = 0
    deaths = []
    for seed in seeds:
        game = ET.MiniTetris(seed)
        while not game.game_over:
            mv = policy(game)
            total_calls += 1
            if mv is not None and mv in game.legal_moves(game.queue[game.step_idx]):
                valid_calls += 1
                game.apply_move(mv[0], mv[1])
            else:
                game.game_over = True
                deaths.append((seed, game.step_idx, mv))
        total_lines += game.lines_cleared
        total_moves += game.moves_survived
        total_holes += game.count_holes()
    n = max(len(seeds), 1)
    ml, mm, mh = total_lines / n, total_moves / n, total_holes / n
    vr = valid_calls / max(total_calls, 1)
    return {
        "mean_lines_cleared": round(ml, 4),
        "mean_moves_survived": round(mm, 4),
        "mean_holes": round(mh, 4),
        "valid_move_rate": round(vr, 4),
        "composite_score": round(ml * 10.0 + mm * 0.5 - mh * 0.25 + vr * 2.0, 4),
        "n_deaths_by_illegal": len(deaths),
    }


def main() -> None:
    seeds = ET.TEST_SEEDS
    print(f"=== Tetris benchmark headroom analysis (test seeds {seeds[0]}..{seeds[-1]}) ===")
    print(f"board {ET.BOARD_W}x{ET.BOARD_H}, MAX_MOVES={ET.MAX_MOVES}\n")

    rows = []
    rows.append(("oracle 2-ply", evaluate_policy(lambda g: policy_oracle(g, 2), seeds)))
    rows.append(("oracle 1-ply", evaluate_policy(lambda g: policy_oracle(g, 1), seeds)))
    rows.append(("first legal", evaluate_policy(policy_first_legal, seeds)))
    rows.append(("random legal", evaluate_policy(make_policy_random(0), seeds)))
    for t in [(0, 0), (0, 2), (1, 2), (0, 1)]:
        rows.append((f"const R{t[0]}C{t[1]}", evaluate_policy(policy_const(t), seeds)))

    hdr = f"{'policy':16} {'comp':>9} {'lines':>7} {'moves':>7} {'holes':>7} {'valid':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows:
        print(
            f"{name:16} {r['composite_score']:9.3f} {r['mean_lines_cleared']:7.3f} "
            f"{r['mean_moves_survived']:7.3f} {r['mean_holes']:7.3f} {r['valid_move_rate']:7.3f}"
        )

    # How often is each (rot,col) token legal at step 0, and how good is it?
    print("\n=== legality frequency of constant tokens across all test-seed step-0 states ===")
    from collections import Counter

    legal_cnt = Counter()
    for seed in seeds:
        g = ET.MiniTetris(seed)
        for mv in g.legal_moves(g.queue[0]):
            legal_cnt[mv] += 1
    for mv, c in sorted(legal_cnt.items()):
        print(f"  R{mv[0]}C{mv[1]}: legal in {c}/{len(seeds)} step-0 states")

    # Distribution of how many legal moves exist, and oracle choice distribution
    print("\n=== oracle move choice distribution (2-ply, full games) ===")
    choice = Counter()
    nlegal = Counter()
    for seed in seeds:
        g = ET.MiniTetris(seed)
        while not g.game_over:
            lm = g.legal_moves(g.queue[g.step_idx])
            nlegal[len(lm)] += 1
            mv = policy_oracle(g, 2)
            if mv is None:
                break
            choice[mv] += 1
            g.apply_move(*mv)
    tot = sum(choice.values())
    print(f"  total oracle moves: {tot}")
    for mv, c in choice.most_common(12):
        print(f"    R{mv[0]}C{mv[1]}: {c:4d} ({100*c/max(tot,1):5.1f}%)")
    print(f"  rotation marginal: { {r: sum(c for (rr,_),c in choice.items() if rr==r) for r in range(4)} }")
    print(f"  column   marginal: { {cc: sum(c for (_,c2),c in choice.items() if c2==cc) for cc in range(6)} }")
    print(f"  n_legal_moves histogram: {dict(sorted(nlegal.items()))}")


if __name__ == "__main__":
    main()
