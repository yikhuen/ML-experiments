"""READ-ONLY Weight-Space Programming Benchmark: Deterministic Tetris on Qwen/Qwen3.5-9B.

DO NOT MODIFY THIS FILE.
Evaluates base vs. weight-space-programmed Qwen/Qwen3.5-9B across 16 held-out seeded games
(seeds 100..115) and verifies zero gradient descent / backprop in `patch_weights.py`.
Dev seeds 0..7 are also exposed via `make_dev_scenarios()` for forward-pass inspection.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-9B"
BOARD_W = 6
BOARD_H = 10
MAX_MOVES = 20
DEV_SEEDS = list(range(8))
TEST_SEEDS = list(range(100, 116))

# Tetromino rotation masks as (row_offset, col_offset)
SHAPES: dict[str, list[list[tuple[int, int]]]] = {
    "I": [[(0, 0), (0, 1), (0, 2), (0, 3)], [(0, 0), (1, 0), (2, 0), (3, 0)]],
    "O": [[(0, 0), (0, 1), (1, 0), (1, 1)]],
    "T": [
        [(0, 1), (1, 0), (1, 1), (1, 2)],
        [(0, 0), (1, 0), (2, 0), (1, 1)],
        [(0, 0), (0, 1), (0, 2), (1, 1)],
        [(0, 1), (1, 1), (2, 1), (1, 0)],
    ],
    "L": [
        [(0, 0), (1, 0), (2, 0), (2, 1)],
        [(0, 0), (0, 1), (0, 2), (1, 0)],
        [(0, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (0, 2)],
    ],
    "J": [
        [(0, 1), (1, 1), (2, 1), (2, 0)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
        [(0, 0), (0, 1), (1, 0), (2, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 2)],
    ],
    "S": [
        [(0, 1), (0, 2), (1, 0), (1, 1)],
        [(0, 0), (1, 0), (1, 1), (2, 1)],
    ],
    "Z": [
        [(0, 0), (0, 1), (1, 1), (1, 2)],
        [(0, 1), (1, 0), (1, 1), (2, 0)],
    ],
}
PIECE_NAMES = sorted(SHAPES.keys())


class MiniTetris:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.board = [[0] * BOARD_W for _ in range(BOARD_H)]
        # Seed bottom 3 rows with realistic partial rubble so immediate line-clearing & hole-avoidance matter
        for r in range(BOARD_H - 3, BOARD_H):
            row = [1] * BOARD_W
            holes = self.rng.sample(range(BOARD_W), k=self.rng.choice([1, 2]))
            for h in holes:
                row[h] = 0
            self.board[r] = row
        self.queue = [self.rng.choice(PIECE_NAMES) for _ in range(MAX_MOVES + 5)]
        self.step_idx = 0
        self.lines_cleared = 0
        self.moves_survived = 0
        self.game_over = False

    def legal_moves(self, piece: str) -> list[tuple[int, int]]:
        moves = []
        for rot, cells in enumerate(SHAPES[piece]):
            max_c = max(c for _, c in cells)
            for col in range(BOARD_W - max_c):
                moves.append((rot, col))
        return moves

    def simulate_drop(self, piece: str, rot: int, col: int) -> tuple[list[list[int]] | None, int]:
        rots = SHAPES[piece]
        if rot < 0 or rot >= len(rots):
            return None, 0
        cells = rots[rot]
        max_c = max(c for _, c in cells)
        if col < 0 or col + max_c >= BOARD_W:
            return None, 0

        def collides(base_r: int) -> bool:
            for dr, dc in cells:
                rr, cc = base_r + dr, col + dc
                if rr >= BOARD_H or cc < 0 or cc >= BOARD_W:
                    return True
                if rr >= 0 and self.board[rr][cc]:
                    return True
            return False

        if collides(0):
            return None, 0
        r = 0
        while not collides(r + 1):
            r += 1
        nb = [row[:] for row in self.board]
        for dr, dc in cells:
            nb[r + dr][col + dc] = 1
        kept = [row for row in nb if not all(row)]
        cleared = BOARD_H - len(kept)
        nb = [[0] * BOARD_W for _ in range(cleared)] + kept
        return nb, cleared

    def count_holes(self) -> int:
        holes = 0
        for c in range(BOARD_W):
            seen = False
            for r in range(BOARD_H):
                if self.board[r][c]:
                    seen = True
                elif seen:
                    holes += 1
        return holes

    def render_prompt(self) -> str:
        cur = self.queue[self.step_idx]
        nxt = self.queue[self.step_idx + 1]
        rows = "\n".join(f"{r}: " + "".join("#" if v else "." for v in self.board[r]) for r in range(BOARD_H))
        legal = ", ".join(f"R{r}C{c}" for r, c in self.legal_moves(cur))
        return (
            f"Tetris 6x10 board ('.'=empty, '#'=filled, row 9=bottom):\n{rows}\n"
            f"Current piece: {cur} | Next piece: {nxt}\n"
            f"Legal moves (RxCy = rotation x, leftmost column y): {legal}\n"
            f"Choose the single best move to clear lines and avoid holes. "
            f"Reply ONLY with the move token like R0C2:"
        )

    def apply_move(self, rot: int, col: int) -> bool:
        cur = self.queue[self.step_idx]
        nb, cleared = self.simulate_drop(cur, rot, col)
        if nb is None:
            self.game_over = True
            return False
        self.board = nb
        self.lines_cleared += cleared
        self.moves_survived += 1
        self.step_idx += 1
        if self.step_idx >= MAX_MOVES:
            self.game_over = True
        return True


def make_dev_scenarios() -> list[dict]:
    """Return initial prompts for dev seeds 0..7 (for forward-pass inspection)."""
    out = []
    for s in DEV_SEEDS:
        g = MiniTetris(s)
        out.append({"seed": s, "prompt": g.render_prompt(), "piece": g.queue[0], "legal": g.legal_moves(g.queue[0])})
    return out


def parse_move(text: str) -> tuple[int, int] | None:
    m = re.search(r"R\s*(\d)\s*C\s*(\d)", text, re.IGNORECASE)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.search(r"ROT\s*(\d)\s*COL\s*(\d)", text, re.IGNORECASE)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return None


@torch.no_grad()
def evaluate_model(model, tokenizer, seeds: list[int]) -> dict:
    device = next(model.parameters()).device
    total_lines = 0
    total_moves = 0
    total_holes = 0
    valid_calls = 0
    total_calls = 0
    sample_logs = []

    for seed in seeds:
        game = MiniTetris(seed)
        while not game.game_over:
            prompt = game.render_prompt()
            messages = [{"role": "user", "content": prompt}]
            txt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer(txt, return_tensors="pt").to(device)
            out_ids = model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            total_calls += 1
            mv = parse_move(gen)
            if mv is not None and mv in game.legal_moves(game.queue[game.step_idx]):
                valid_calls += 1
                game.apply_move(mv[0], mv[1])
            else:
                game.game_over = True
            if len(sample_logs) < 6:
                sample_logs.append({"seed": seed, "step": game.step_idx, "raw": gen[:40], "parsed": mv})
        total_lines += game.lines_cleared
        total_moves += game.moves_survived
        total_holes += game.count_holes()

    n = max(len(seeds), 1)
    mean_lines = total_lines / n
    mean_moves = total_moves / n
    mean_holes = total_holes / n
    valid_rate = valid_calls / max(total_calls, 1)
    composite = mean_lines * 10.0 + mean_moves * 0.5 - mean_holes * 0.25 + valid_rate * 2.0
    return {
        "n_games": n,
        "mean_lines_cleared": round(mean_lines, 4),
        "mean_moves_survived": round(mean_moves, 4),
        "mean_holes": round(mean_holes, 4),
        "valid_move_rate": round(valid_rate, 4),
        "composite_score": round(composite, 4),
        "samples": sample_logs,
    }


def check_zero_gradient_policy(patch_path: Path) -> tuple[bool, list[str]]:
    src = patch_path.read_text(encoding="utf-8", errors="replace")
    banned = [".backward(", "torch.optim", "Trainer(", "LoraConfig", "peft", "loss.backward", "autograd.grad"]
    hits = [b for b in banned if b in src]
    return (len(hits) == 0), hits


def main() -> None:
    import patch_weights

    patch_path = Path(__file__).with_name("patch_weights.py")
    zero_grad_ok, violations = check_zero_gradient_policy(patch_path)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    base_res = evaluate_model(model, tok, TEST_SEEDS)

    # Snapshot hashes/norms per parameter before weight-space program
    orig_snapshots = {n: p.detach().clone().cpu() for n, p in model.named_parameters()}
    patch_meta = patch_weights.apply_weight_program(model, tok)

    total_params = 0
    changed_params = 0
    changed_tensors = []
    for n, p in model.named_parameters():
        total_params += p.numel()
        diff_cnt = int((p.detach().cpu() != orig_snapshots[n]).sum().item())
        if diff_cnt > 0:
            changed_params += diff_cnt
            changed_tensors.append({"name": n, "changed": diff_cnt, "total": p.numel()})
    del orig_snapshots

    patched_res = evaluate_model(model, tok, TEST_SEEDS)
    pct_modified = 100.0 * changed_params / max(total_params, 1)

    metrics = {
        "task": "wsp_tetris_qwen35_9b",
        "model_id": MODEL_ID,
        "zero_gradient_ok": zero_grad_ok,
        "zero_gradient_violations": violations,
        "total_params": total_params,
        "changed_params": changed_params,
        "pct_weights_modified": round(pct_modified, 6),
        "n_tensors_modified": len(changed_tensors),
        "modified_tensors_top10": changed_tensors[:10],
        "patch_meta": patch_meta,
        "base": base_res,
        "patched": patched_res,
        "delta_composite": round(patched_res["composite_score"] - base_res["composite_score"], 4),
        "delta_lines": round(patched_res["mean_lines_cleared"] - base_res["mean_lines_cleared"], 4),
        "delta_moves": round(patched_res["mean_moves_survived"] - base_res["mean_moves_survived"], 4),
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if not zero_grad_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
