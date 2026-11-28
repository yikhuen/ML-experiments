"""Pick the mitigation hyperparameters on HELD-OUT benchmarks.

`eval_loops.py` scores `make_multihop_benchmark(seed=2026)`. Selecting damping / halting
thresholds on that same set would make the reported mitigated gain a fit to the scored items, so
every number here comes from different seeds (20261, 20262, ...), and the chosen config is then
reported on seed=2026 without further adjustment.

  --stage screen   13 configs x 32 held-out items, at p=12 (where naive collapses) and p=3
                   (to check the trained depth does not regress).
  --stage confirm  the shortlisted configs x 64 held-out items, across p in {3, 6, 12, 16}.

Both stages call `loop_engine.run_looped_batch` -- the exact code path the evaluator uses.
Results are appended to `calibration.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as eng  # noqa: E402
from eval_loops import extract_node, make_multihop_benchmark  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).with_name("calibration.json")

# (name, LoopControl kwargs). `native_passes=3` is the default, so unless a config says otherwise
# the mitigation touches only the extrapolated passes (4+) and p<=3 stays bit-exact naive.
# `native_passes=1` reproduces the first, ungated screening round (see `screen_ungated` in
# calibration.json), which is what showed that damping the trained passes costs accuracy at p=3.
CONFIGS: list[tuple[str, dict]] = [
    ("naive", {}),
    ("damp0.5", {"damp_beta": 0.5}),
    ("damp0.25", {"damp_beta": 0.25}),
    ("damp0.1", {"damp_beta": 0.1}),
    ("renorm", {"renorm_alpha": 1.0}),
    ("damp0.5+renorm", {"damp_beta": 0.5, "renorm_alpha": 1.0}),
    ("damp0.25+renorm", {"damp_beta": 0.25, "renorm_alpha": 1.0}),
    ("damp0.1+renorm", {"damp_beta": 0.1, "renorm_alpha": 1.0}),
    ("gate0.5", {"message_scale": 0.5}),
    ("damp0.25+renorm+gate0.75", {"damp_beta": 0.25, "renorm_alpha": 1.0, "message_scale": 0.75}),
    ("halt0.05", {"halt_tau": 0.05}),
    ("halt0.15", {"halt_tau": 0.15}),
    ("damp0.25+renorm+halt0.15", {"damp_beta": 0.25, "renorm_alpha": 1.0, "halt_tau": 0.15}),
    # ungated variants, kept so the gate itself can be re-measured
    ("ungated-damp0.5+renorm", {"damp_beta": 0.5, "renorm_alpha": 1.0, "native_passes": 1}),
    ("ungated-damp0.25", {"damp_beta": 0.25, "native_passes": 1}),
]


def log(*a):
    print(*a, flush=True)


def held_out(n_seeds: int) -> list[dict]:
    items: list[dict] = []
    for s in range(n_seeds):
        for it in make_multihop_benchmark(seed=20261 + s):
            items.append({**it, "id": f"s{s}_{it['id']}"})
    return items


def score(model, tok, items, ctrl, p):
    t0 = time.time()
    out = eng.run_looped_batch(model, tok, items, num_passes=p, control=ctrl, record=True)
    preds = out["predictions"]
    ok = [extract_node(pr) == it["answer"] for pr, it in zip(preds, items)]
    by_hops: dict[int, list[int]] = {}
    for flag, it in zip(ok, items):
        by_hops.setdefault(it["hops"], []).append(int(flag))
    st = out["norm_stats"]
    return {
        "acc": round(sum(ok) / len(ok), 4),
        "n_correct": int(sum(ok)),
        "n": len(ok),
        "acc_by_hops": {str(h): round(sum(v) / len(v), 4) for h, v in sorted(by_hops.items())},
        "rms_growth": st.get("decode_rms_growth"),
        "cos_update_mean": st.get("decode_cos_update_mean"),
        "oscillating_pass_frac": st.get("decode_oscillating_pass_frac"),
        "rel_delta_last": st.get("decode_rel_delta_last"),
        "eff_passes": st.get("decode_mean_effective_passes"),
        "seconds": round(time.time() - t0, 1),
        "sample": preds[:3],
        # full per-pass trajectory: this is what the halting threshold is read off
        "trajectory": st.get("trajectory"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "confirm"], required=True)
    ap.add_argument("--configs", nargs="*", default=None, help="subset of config names")
    ap.add_argument("--tag", default=None, help="key to store the results under (default: stage)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    if args.stage == "screen":
        items, passes = held_out(1), (12, 3)
    else:
        items, passes = held_out(2), (3, 6, 12, 16)
    log(f"stage={args.stage} held-out items={len(items)} passes={passes}")

    chosen = [(n, k) for n, k in CONFIGS if args.configs is None or n in args.configs]
    results: dict[str, dict] = {}
    tag = args.tag or args.stage
    payload = json.loads(OUT.read_text()) if OUT.exists() else {}

    for name, kwargs in chosen:
        ctrl = eng.LoopControl(**kwargs)
        results[name] = {"control_kwargs": kwargs, "control_resolved": asdict(ctrl)}
        row = []
        for p in passes:
            r = score(model, tok, items, ctrl, p)
            results[name][f"p{p}"] = r
            row.append(f"p{p}: acc={r['acc']:.3f} ({r['n_correct']}/{r['n']}) eff={r['eff_passes']} "
                       f"rel={r['rel_delta_last']} rmsg={r['rms_growth']} "
                       f"osc={r['oscillating_pass_frac']} {r['seconds']}s")
        log(f"  {name:28s} " + " | ".join(row))
        # written after every config so a killed job still leaves usable results
        payload[tag] = {
            "held_out_seeds": [20261 + i for i in range(1 if args.stage == "screen" else 2)],
            "n_items": len(items),
            "pass_grid": list(passes),
            "results": results,
        }
        OUT.write_text(json.dumps(payload, indent=2))

    log(f"wrote {OUT.name} under key {tag!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
