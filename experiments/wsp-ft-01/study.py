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


GROUPS = ("embed_tokens", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj", "input_layernorm",
          "post_attention_layernorm", "model.norm")


def _group_of(name: str) -> str | None:
    if name.endswith("model.norm.weight"):
        return "model.norm"
    for g in GROUPS:
        if g in name:
            return g
    return None


def snapshot(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@torch.no_grad()
def displacement_table(model, snap: dict) -> dict:
    """Relative movement ||dW||_F / ||W0||_F per tensor group after adaptation.

    This is the quantity the invariant rescalings are designed to manipulate,
    so measuring it tells us whether a knob actually did anything -- rather
    than inferring it from the accuracy alone.
    """
    acc: dict[str, list[float]] = {}
    for n, p in model.named_parameters():
        g = _group_of(n)
        if g is None or n not in snap:
            continue
        w0 = snap[n].float()
        d = (p.detach().float() - w0).norm().item()
        base = w0.norm().item()
        acc.setdefault(g, []).append(d / max(base, 1e-12))
    return {g: round(sum(v) / len(v), 6) for g, v in sorted(acc.items())}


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
    ap.add_argument("--dump-preds", type=int, default=0,
                    help="print N sample predictions per arm (error analysis)")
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

    # One pristine model per arm. Reloading (rather than restoring tensors in
    # place) is deliberate: an arm that unties lm_head replaces a Parameter
    # object, so any cached name->tensor map goes stale and state silently
    # leaks into the next arm. Reloading costs a few seconds and removes the
    # entire class of bug.
    identity_step0 = None
    for arm in args.arms.split(","):
        arm = arm.strip()
        if not arm:
            continue
        t0 = time.time()
        model = pw.load_base()
        cfg = pw.build_config(arm)

        nll_before = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS)
        report = pw.apply_program(model, tok, cfg)
        bf16_roundtrip(model)
        nll_after = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS)

        snap = snapshot(model)
        res = locked_recipe.run_adaptation(
            None, adapt, test, model=model, tok=tok, label=arm,
            dump_preds=args.dump_preds,
        )
        res["relative_displacement_after_adapt"] = displacement_table(model, snap)
        del snap
        res["program"] = report

        # Sharpest invariance test available: for an exactly function-preserving
        # program the loss on the very first adaptation batch -- recorded before
        # that batch's optimizer step -- must match identity's bit for bit.
        step0 = res["adapt_losses"][0]["loss"]
        if arm == "identity":
            identity_step0 = step0
        claims_fp = report["exactly_function_preserving_program"]
        res["invariance_check"] = {
            "pre_adapt_nll_base": round(nll_before, 6),
            "pre_adapt_nll_programmed": round(nll_after, 6),
            "nll_abs_delta": round(abs(nll_after - nll_before), 8),
            "step0_adapt_loss": step0,
            "identity_step0_adapt_loss": identity_step0,
            "step0_matches_identity": (
                None if identity_step0 is None else step0 == identity_step0
            ),
            "claims_function_preserving": claims_fp,
        }
        if claims_fp and identity_step0 is not None and step0 != identity_step0:
            res["invariance_check"]["VIOLATION"] = (
                "program claims to be function-preserving but changed the "
                f"step-0 adaptation loss ({step0} vs {identity_step0})"
            )

        n, k = res["test_n"], res["test_correct"]
        phat = k / n
        res["stderr"] = round((phat * (1 - phat) / n) ** 0.5, 4)
        res["wall_s"] = round(time.time() - t0, 1)
        results["arms"][arm] = res

        ic = res["invariance_check"]
        disp = res["relative_displacement_after_adapt"]
        hot = sorted(disp.items(), key=lambda kv: -kv[1])[:3]
        flag = "  <-- INVARIANCE VIOLATION" if "VIOLATION" in ic else ""
        fp = "fp" if claims_fp else "  "
        print(f"[study] {arm:14s} acc={res['post_adapt_accuracy']:.4f}+-{res['stderr']:.4f} "
              f"({k}/{n})  loss {step0:.3f}->{res['adapt_losses'][-1]['loss']:.3f}  "
              f"{fp} nll_d={ic['nll_abs_delta']:.1e}  "
              f"moved[{', '.join(f'{a}={b:.3f}' for a, b in hot)}]  "
              f"{res['wall_s']}s{flag}", flush=True)

        del model
        torch.cuda.empty_cache()

    ranked = sorted(results["arms"].items(),
                    key=lambda kv: -kv[1]["post_adapt_accuracy"])
    results["ranking"] = [{"arm": k, "acc": v["post_adapt_accuracy"]} for k, v in ranked]
    print("\n[study] ranking on", args.pool)
    for r in results["ranking"]:
        print(f"   {r['arm']:14s} {r['acc']:.4f}")
    if "identity" in results["arms"]:
        base = results["arms"]["identity"]["post_adapt_accuracy"]
        print(f"   (identity reference = {base:.4f})")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"[study] wrote {args.out}")


if __name__ == "__main__":
    main()
