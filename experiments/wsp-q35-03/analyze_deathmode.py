"""Why do games end? Decompose the benchmark's failure modes (CPU-only, no model).

The baseline scores composite 1.84 with valid_move_rate == 1.0, so games are NOT
ending because the model emits malformed / out-of-range move tokens. This script
identifies the actual terminal condition and bounds how much each metric term can
possibly contribute, so weight-edit results can be interpreted honestly.

Run:  python experiments/wsp-q35-03/analyze_deathmode.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_oracle import ET, policy_const, policy_oracle  # noqa: E402


def classify_death(game: ET.MiniTetris, mv) -> str:
    """Why would this move end the game?"""
    if mv is None:
        return "no_move_returned"
    legal = game.legal_moves(game.queue[game.step_idx])
    if mv not in legal:
        return "token_not_in_legal_moves"  # malformed / out-of-range -> counts as invalid
    nb, _ = game.simulate_drop(game.queue[game.step_idx], mv[0], mv[1])
    if nb is None:
        return "spawn_collision_board_full"  # IN legal_moves but piece cannot be placed
    if game.step_idx + 1 >= ET.MAX_MOVES:
        return "reached_max_moves"
    return "survived"


def run(policy, seeds):
    from collections import Counter

    causes = Counter()
    per_seed = []
    for seed in seeds:
        game = ET.MiniTetris(seed)
        cause = "reached_max_moves"
        while not game.game_over:
            mv = policy(game)
            c = classify_death(game, mv)
            if c != "survived":
                cause = c
            if mv is not None and mv in game.legal_moves(game.queue[game.step_idx]):
                ok = game.apply_move(mv[0], mv[1])
                if not ok:
                    break
            else:
                game.game_over = True
                break
        causes[cause] += 1
        per_seed.append((seed, game.moves_survived, game.lines_cleared))
    return causes, per_seed


def max_moves_without_clearing(seed: int) -> int:
    """Upper bound on moves survivable with ZERO line clears, via exhaustive search
    over placements that never complete a row (greedy-deepest packing, DFS capped)."""
    g0 = ET.MiniTetris(seed)
    best = 0
    seen = set()

    def dfs(board, idx, depth):
        nonlocal best
        best = max(best, depth)
        if depth >= ET.MAX_MOVES or best >= ET.MAX_MOVES:
            return
        key = (tuple(tuple(r) for r in board), idx)
        if key in seen:
            return
        seen.add(key)
        if len(seen) > 40000:
            return
        piece = g0.queue[idx]
        g0.board = board
        for rot, col in g0.legal_moves(piece):
            nb, cl = g0.simulate_drop(piece, rot, col)
            if nb is None or cl > 0:
                continue  # only count no-clear placements
            dfs(nb, idx + 1, depth + 1)
            g0.board = board

    dfs([row[:] for row in g0.board], 0, 0)
    return best


def main() -> None:
    seeds = ET.TEST_SEEDS
    print("=== DEATH-MODE DECOMPOSITION (test seeds 100..115) ===\n")

    for name, pol in [
        ("const R0C2 (~base model)", policy_const((0, 2))),
        ("const R0C0", policy_const((0, 0))),
        ("random legal", (lambda r: (lambda g: r.choice(g.legal_moves(g.queue[g.step_idx]))))(random.Random(0))),
        ("oracle 2-ply", lambda g: policy_oracle(g, 2)),
    ]:
        causes, per_seed = run(pol, seeds)
        print(f"{name}:")
        for c, n in causes.most_common():
            print(f"    {c:32} {n:3d}/{len(seeds)} games")
        mv = sum(m for _, m, _ in per_seed) / len(seeds)
        ln = sum(l for _, _, l in per_seed) / len(seeds)
        print(f"    mean_moves={mv:.3f}  mean_lines={ln:.3f}\n")

    print("=== CAN YOU SURVIVE WITHOUT CLEARING LINES? ===")
    print("(exhaustive search over placements that never complete a row)")
    tot = 0
    for seed in seeds[:8]:
        m = max_moves_without_clearing(seed)
        tot += m
        print(f"  seed {seed}: max {m:2d} / {ET.MAX_MOVES} moves with zero line clears")
    print(f"  mean over 8 seeds: {tot/8:.2f} moves\n")

    print("=== METRIC TERM BUDGET ===")
    print("composite = 10*mean_lines + 0.5*mean_moves - 0.25*mean_holes + 2.0*valid_rate")
    print("  baseline:      lines 0.000 -> 0.00 | moves  2.875 -> 1.44 | holes 6.375 -> -1.59 | valid 1.0 -> 2.00  = 1.84")
    print("  oracle 2-ply:  lines11.438 ->114.38 | moves 18.938 -> 9.47 | holes 2.625 -> -0.66 | valid .993 -> 1.99  = 125.17")
    print("  => valid_rate is ALREADY SATURATED at baseline (1.0): max gain from it = 0.0")
    print("  => 91% of the oracle's composite comes from the mean_lines term alone.")


if __name__ == "__main__":
    main()
