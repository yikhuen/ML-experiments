"""Render a clean side-by-side base vs. trained comparison from the evaluator's metrics JSONs.

Local-only (no GPU, no model load):
    python experiments/swarm-s3-01/report.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

ROWS = [
    ("solve_rate", "solve rate", "{:.3f}", "higher"),
    ("mean_team_reward", "mean team reward R", "{:.4f}", "higher"),
    ("mean_team_tokens", "mean team tokens", "{:.1f}", "lower"),
    ("token_efficiency", "token efficiency", "{:.3f}", "higher"),
    ("mean_messages", "mean messages", "{:.2f}", "-"),
    ("mean_broadcasts", "mean broadcasts", "{:.2f}", "-"),
]


def fmt(v, spec: str) -> str:
    try:
        return spec.format(v)
    except (TypeError, ValueError):
        return str(v)


def table(base: dict, trained: dict, key: str, title: str) -> str:
    b, t = base.get(key, {}), trained.get(key, {})
    n_agents = b.get("n_agents", "?")
    n_probs = b.get("n_problems", "?")
    out = [f"### {title}  (N={n_agents}, {n_probs} problems)", "",
           "| metric | base | trained | delta | good |",
           "|---|---|---|---|---|"]
    for key_m, label, spec, good in ROWS:
        bv, tv = b.get(key_m), t.get(key_m)
        if isinstance(bv, (int, float)) and isinstance(tv, (int, float)):
            delta = f"{tv - bv:+.4g}"
        else:
            delta = "-"
        out.append(f"| {label} | {fmt(bv, spec)} | {fmt(tv, spec)} | {delta} | {good} |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    base_p, trained_p = HERE / "metrics_base.json", HERE / "metrics.json"
    if not base_p.exists() or not trained_p.exists():
        raise SystemExit(f"need both {base_p.name} and {trained_p.name}")
    base = json.loads(base_p.read_text())
    trained = json.loads(trained_p.read_text())

    md = ["# s^3 cooperative swarm: base vs. Team-Relative GRPO", "",
          f"- model: `{base['model_id']}`",
          f"- base checkpoint: `{base['checkpoint']}`",
          f"- trained checkpoint: `{trained['checkpoint']}`",
          "- reward: `R = S * (1 - 0.25 * min(1, team_tokens / (N * 512)))`", ""]
    md.append(table(base, trained, "eval_n4", "In-distribution team size"))
    md.append(table(base, trained, "eval_n6_generalization", "Held-out scale (never trained on)"))

    for name, blob in (("base", base), ("trained", trained)):
        s = blob["eval_n4"]["samples"][0]
        md.append(f"- {name} N=4 sample (seed {s['seed']}): target `{s['target']}`, "
                  f"solved={s['solved']}, submitted={s['submitted']}, "
                  f"msgs={s['msgs']}, bcasts={s['bcasts']}, tokens={s['tokens']}")

    text = "\n".join(md) + "\n"
    (HERE / "RESULTS.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
