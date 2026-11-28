"""Score candidate weight-space programs on the DISJOINT proxy task pool.

Selection protocol
------------------
Hyperparameters are chosen here, on `aux_tasks.PROXY_FAMILIES`, which share no
prompt and no defining operation with `eval_adapt.py`'s held-out families. The
official harness is run only to produce reported headline numbers, never to
pick an arm -- otherwise "best of N on the test set" would inflate the result.

Each arm is evaluated through the exact locked recipe, including a bf16
round-trip so that in-process evaluation matches what `eval_adapt.py` sees when
it loads a saved checkpoint with dtype=bfloat16.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

import aux_tasks
import locked_recipe
import program_weights as pw
from generic_text import GENERIC_TEXTS


def bf16_roundtrip(model) -> None:
    """Emulate save_pretrained(bf16) -> from_pretrained(dtype=bf16) -> .float()."""
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16).to(torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="comma-separated arm names")
    ap.add_argument("--pool", default="proxy", choices=["proxy", "official"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-firewall", action="store_true")
    args = ap.parse_args()

    results = {"pool": args.pool, "arms": {}}

    if not args.skip_firewall:
        results["firewall"] = aux_tasks.verify_firewall()

    if args.pool == "proxy":
        adapt, test = aux_tasks.proxy_splits()
    else:
        from eval_adapt import get_adaptation_splits
        adapt, test = get_adaptation_splits()
        print("[study] WARNING: scoring on the OFFICIAL held-out pool. "
              "Use for reporting only, never for arm selection.")

    tok = locked_recipe.load_tokenizer()
    model = pw.load_base()
    base_sd = {n: p.detach().to("cpu", torch.bfloat16).clone()
               for n, p in model.named_parameters()}
    params = dict(model.named_parameters())
    print(f"[study] base loaded: {sum(p.numel() for p in params.values()) / 1e6:.1f}M params")

    for arm in args.arms.split(","):
        arm = arm.strip()
        if not arm:
            continue
        t0 = time.time()
        with torch.no_grad():                     # restore pristine base weights
            for n, p in params.items():
                p.data.copy_(base_sd[n].to(p.device, torch.float32))
        torch.cuda.empty_cache()

        cfg = pw.build_config(arm)
        nll_before = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS)
        report = pw.apply_program(model, tok, cfg)
        bf16_roundtrip(model)
        nll_after = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS)

        res = locked_recipe.run_adaptation(None, adapt, test, model=model, tok=tok, label=arm)
        res["program"] = report
        res["invariance_check"] = {
            "pre_adapt_nll_base": round(nll_before, 6),
            "pre_adapt_nll_programmed": round(nll_after, 6),
            "abs_delta": round(abs(nll_after - nll_before), 6),
            "claims_function_preserving": report["exactly_function_preserving_program"],
        }
        res["wall_s"] = round(time.time() - t0, 1)
        results["arms"][arm] = res

        ic = res["invariance_check"]
        print(f"[study] {arm:14s} acc={res['post_adapt_accuracy']:.4f} "
              f"({res['test_correct']}/{res['test_n']})  "
              f"loss {res['adapt_losses'][0]['loss']:.3f}->{res['adapt_losses'][-1]['loss']:.3f}  "
              f"nll {ic['pre_adapt_nll_base']:.4f}->{ic['pre_adapt_nll_programmed']:.4f} "
              f"(d={ic['abs_delta']:.2e})  {res['wall_s']}s", flush=True)

    ranked = sorted(results["arms"].items(),
                    key=lambda kv: -kv[1]["post_adapt_accuracy"])
    results["ranking"] = [{"arm": k, "acc": v["post_adapt_accuracy"]} for k, v in ranked]
    print("\n[study] ranking on", args.pool)
    for r in results["ranking"]:
        print(f"   {r['arm']:14s} {r['acc']:.4f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"[study] wrote {args.out}")


if __name__ == "__main__":
    main()
