"""CPU-only sanity check of the heuristic teacher on DEV seeds (stubs torch/transformers)."""

import sys
import types

for name in ["torch", "transformers"]:
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.no_grad = lambda: (lambda f: f)
            m.AutoModelForCausalLM = m.AutoTokenizer = None
            sys.modules[name] = m

import eval_tetris as et  # noqa: E402
import teacher  # noqa: E402

lines = moves = holes = 0
for s in et.DEV_SEEDS:
    g = et.MiniTetris(s)
    while not g.game_over:
        g.apply_move(*teacher.best_move(g))
    print(f"seed {s}: lines={g.lines_cleared} moves={g.moves_survived} holes={g.count_holes()}")
    lines += g.lines_cleared
    moves += g.moves_survived
    holes += g.count_holes()
n = len(et.DEV_SEEDS)
ml, mm, mh = lines / n, moves / n, holes / n
print(f"mean lines={ml:.3f} moves={mm:.3f} holes={mh:.3f} composite~{ml*10+mm*0.5-mh*0.25+2:.2f}")
