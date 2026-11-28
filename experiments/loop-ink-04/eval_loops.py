"""READ-ONLY Evaluator: Looped-Transformer Deep-Recurrence & Overthinking Benchmark (Inkling-2-Mini).

DO NOT MODIFY THIS FILE.
Evaluates `thinkingmachines/Inkling-2-Mini` (core_start=6, core_end=18, default num_passes=3, gate_rank=64)
on 32 verifiable variable-depth multi-hop pointer-chaining & modular-state tracking tasks (hops 4, 8, 12, 16)
across loop depths p in [1, 3, 6, 9, 12, 16], tracking accuracy, hidden-state norm growth, and overthinking flip rate.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PASS_GRID = [1, 3, 6, 9, 12, 16]


def make_multihop_benchmark(seed: int = 2026) -> list[dict]:
    """32 deterministic verifiable multi-hop reasoning problems (8 each at 4, 8, 12, 16 hops)."""
    rng = random.Random(seed)
    items = []
    nodes = [f"N{i:02d}" for i in range(1, 45)]
    for hops in (4, 8, 12, 16):
        for k in range(8):
            perm = rng.sample(nodes, hops + 5)
            chain = perm[: hops + 1]
            # Add distractor edges
            edges = [(chain[i], chain[i + 1]) for i in range(hops)]
            extra = perm[hops + 1 :]
            for j in range(len(extra) - 1):
                edges.append((extra[j], extra[j + 1]))
            rng.shuffle(edges)
            edge_str = ", ".join(f"{a}->{b}" for a, b in edges)
            prompt = (
                f"Follow the directed pointer chain from start node {chain[0]} for exactly {hops} hops "
                f"using these edges: {edge_str}.\n"
                f"What is the final node after {hops} hops? Reply with ONLY the final node ID like N12."
            )
            items.append({
                "id": f"h{hops}_{k}",
                "hops": hops,
                "start": chain[0],
                "answer": chain[-1],
                "prompt": prompt,
            })
    return items


def extract_node(text: str) -> str | None:
    ms = re.findall(r"\bN\d{2}\b", text.upper())
    return ms[-1] if ms else None


def main() -> None:
    import loop_engine

    items = make_multihop_benchmark()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    # Evaluate both naive loop scaling and mitigated loop scaling across PASS_GRID
    report = {
        "model_id": MODEL_ID,
        "n_items": len(items),
        "pass_grid": PASS_GRID,
        "naive": {},
        "mitigated": {},
    }

    for mode in ("naive", "mitigated"):
        per_item_correct: dict[int, dict[str, bool]] = {}
        for p in PASS_GRID:
            out = loop_engine.run_looped_batch(model, tok, items, num_passes=p, mitigated=(mode == "mitigated"))
            preds = out["predictions"]
            norm_stats = out.get("norm_stats", {})
            correct_map = {}
            by_hops: dict[int, list[int]] = {4: [], 8: [], 12: [], 16: []}
            for item, pred_text in zip(items, preds):
                ok = (extract_node(pred_text) == item["answer"])
                correct_map[item["id"]] = ok
                by_hops[item["hops"]].append(int(ok))
            per_item_correct[p] = correct_map
            acc = sum(correct_map.values()) / len(items)
            report[mode][str(p)] = {
                "acc": round(acc, 4),
                "acc_by_hops": {str(h): round(sum(v) / len(v), 4) for h, v in by_hops.items()},
                "norm_stats": norm_stats,
                "sample_preds": preds[:4],
            }

        # Overthinking flip rate: items right at p=3 that flip wrong at p=12 or p=16
        base_ok = [k for k, v in per_item_correct[3].items() if v]
        flips_12 = sum(1 for k in base_ok if not per_item_correct[12][k])
        flips_16 = sum(1 for k in base_ok if not per_item_correct[16][k])
        report[f"{mode}_overthinking_flip_rate_p12"] = round(flips_12 / max(len(base_ok), 1), 4)
        report[f"{mode}_overthinking_flip_rate_p16"] = round(flips_16 / max(len(base_ok), 1), 4)
        report[f"{mode}_peak_acc"] = max(report[mode][str(p)]["acc"] for p in PASS_GRID)

    report["default_p3_acc"] = report["naive"]["3"]["acc"]
    report["mitigated_gain_over_p3"] = round(report["mitigated_peak_acc"] - report["default_p3_acc"], 4)
    Path(__file__).with_name("metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
