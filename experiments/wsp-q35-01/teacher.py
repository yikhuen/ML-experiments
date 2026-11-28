"""Heuristic Tetris teacher used ONLY to label dev-seed (0..7) states for closed-form weight edits.

Pure python; works on any object exposing the `MiniTetris` interface from `eval_tetris.py`.
"""

from __future__ import annotations

import math

W_LINES = 8.0
W_HOLES = -7.5
W_AGG_H = -0.5
W_BUMP = -0.35
W_MAXH = -1.0
DEAD = -1e4


def board_feats(board: list[list[int]]) -> tuple[int, int, int, int]:
    H, W = len(board), len(board[0])
    heights = []
    holes = 0
    for c in range(W):
        h = 0
        seen = False
        for r in range(H):
            if board[r][c]:
                if not seen:
                    h = H - r
                seen = True
            elif seen:
                holes += 1
        heights.append(h)
    bump = sum(abs(heights[i] - heights[i + 1]) for i in range(W - 1))
    return holes, sum(heights), bump, max(heights)


def static_value(board, cleared: int) -> float:
    holes, agg, bump, maxh = board_feats(board)
    return W_LINES * cleared + W_HOLES * holes + W_AGG_H * agg + W_BUMP * bump + W_MAXH * maxh


def _drop(game, board, piece, rot, col):
    saved = game.board
    game.board = board
    try:
        return game.simulate_drop(piece, rot, col)
    finally:
        game.board = saved


def move_values(game, lookahead: bool = True) -> dict[tuple[int, int], float]:
    """Value of every legal (rot, col) for the current piece (2-ply with known next piece)."""
    cur = game.queue[game.step_idx]
    nxt = game.queue[game.step_idx + 1]
    last_move = game.step_idx + 1 >= 20
    vals = {}
    for rot, col in game.legal_moves(cur):
        nb, cl = _drop(game, game.board, cur, rot, col)
        if nb is None:
            vals[(rot, col)] = DEAD
            continue
        v1 = static_value(nb, cl)
        if lookahead and not last_move:
            best2 = DEAD
            for r2, c2 in game.legal_moves(nxt):
                nb2, cl2 = _drop(game, nb, nxt, r2, c2)
                if nb2 is None:
                    continue
                best2 = max(best2, static_value(nb2, cl + cl2))
            vals[(rot, col)] = best2 if best2 > DEAD else DEAD / 2 + v1
        else:
            vals[(rot, col)] = v1
    return vals


def best_move(game) -> tuple[int, int]:
    vals = move_values(game)
    return max(vals, key=vals.get)
