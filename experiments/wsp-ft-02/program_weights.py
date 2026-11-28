"""Weight-space programming for wsp-ft-02: Reptile meta-initialization of Qwen2.5-0.5B with
base-anchored weight interpolation, selected on held-out *auxiliary* families only.

Meta-trains on auxiliary symbolic task families (aux_tasks.py) that are disjoint from
eval_adapt.py's held-out families, so that the locked 40-step SFT recipe adapts faster.

Pipeline (single H100 run):
  1. Leakage preflight: runs check_leakage.py (subprocess) on the exact training config; aborts on FAIL.
  2. Reptile (Nichol et al., 2018): per outer step, sample one aux family, run K inner steps of the
     locked recipe (AdamW lr 2e-5, wd 0.01, bs 8, clip 1.0, bf16 autocast, fp32 master weights,
     fresh optimizer), then theta <- theta + eps_t * (phi - theta), eps_t linear from --meta-lr to 0.
     --variant reptile_ls adds label smoothing to the *inner-loop* loss only (anti-sharpening).
  3. Candidates theta_a = theta0 + a * (theta - theta0) for a in --alphas (a=0 is the base model).
  4. Selection on held-out aux families (aux_tasks.META_VAL_FAMILIES) with the full locked
     protocol (40 steps, bs 8, 160 adapt cycled, exact-match on 96 test items per family).
     Rule (fixed before any run): max mean post-adapt accuracy; ties -> lower mean final loss.
     Step-0 diagnostics (answer-token CE, EOS CE, entropy, top-1 prob) are recorded per candidate.
  5. Saves bf16 checkpoints (base passthrough control + selected) to a temp dir outside the workspace.
  6. Runs the unmodified eval_adapt.py in fresh subprocesses on base / passthrough / selected ONLY.
  7. Writes metrics.json.

This file never imports eval_adapt.py; it only executes it as a subprocess on finished checkpoints.
eval_adapt.py results are never used for selection; --skip-eval runs never touch eval_adapt.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))
import aux_tasks  # noqa: E402

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
EVAL_SCRIPT = EXP_DIR / "eval_adapt.py"
LEAK_SCRIPT = EXP_DIR / "check_leakage.py"
LOG_STEPS = (0, 9, 19, 29, 39)  # same loss checkpoints the locked benchmark reports


def log(msg: str) -> None:
    print(f"[program_weights {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- recipe pieces
def encode(tok, batch: list[tuple[str, str]]):
    """Same tokenization/masking as the locked recipe: left-padded, prompt+pad tokens masked."""
    fulls = [p + a + tok.eos_token for p, a in batch]
    p_lens = [len(tok.encode(p, add_special_tokens=False)) for p, _ in batch]
    enc = tok(fulls, return_tensors="pt", padding=True).to("cuda")
    labels = enc["input_ids"].clone()
    pad_lens = (enc["attention_mask"] == 0).sum(dim=1).tolist()
    for i, (pl, pad) in enumerate(zip(p_lens, pad_lens)):
        labels[i, : pad + pl] = -100
    return enc, labels


def sft_loss(model, tok, batch, label_smoothing: float = 0.0) -> torch.Tensor:
    enc, labels = encode(tok, batch)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if label_smoothing == 0.0:
            return model(**enc, labels=labels).loss  # identical to the locked recipe
        logits = model(**enc).logits[:, :-1].float()
    tgt = labels[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                           ignore_index=-100, label_smoothing=label_smoothing)


def adapt(model, params, tok, batches, lr: float, wd: float, label_smoothing: float = 0.0) -> list[float]:
    """K steps of the locked recipe with a fresh AdamW (fp32 master weights, clip 1.0)."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=True)
    losses = []
    for batch in batches:
        loss = sft_loss(model, tok, batch, label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.detach())
    del opt
    return [round(float(x), 4) for x in torch.stack(losses).cpu()]


@torch.no_grad()
def step0_diag(model, tok, samples) -> dict:
    """Pre-adaptation calibration on adapt samples: answer-token vs EOS CE, entropy, top-1 prob."""
    model.eval()
    acc = {"ans_ce": [], "eos_ce": [], "entropy": [], "top1_p": []}
    for i in range(0, len(samples), 16):
        enc, labels = encode(tok, samples[i : i + 16])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits[:, :-1].float()
        tgt = labels[:, 1:]
        mask = tgt != -100
        eos_mask = torch.zeros_like(mask)
        eos_mask[:, -1] = True  # left padding => the final label of every row is the appended EOS
        logp = logits.log_softmax(-1)
        ce = -logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        p = logp.exp()
        ent = -(p * logp).sum(-1)
        acc["ans_ce"].append(ce[mask & ~eos_mask])
        acc["eos_ce"].append(ce[eos_mask & mask])
        acc["entropy"].append(ent[mask])
        acc["top1_p"].append(p.max(-1).values[mask])
    model.train()
    return {k: round(float(torch.cat(v).mean()), 4) for k, v in acc.items()}


@torch.no_grad()
def exact_match(model, tok, test: list[tuple[str, str]]) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(test), 16):
        batch = test[i : i + 16]
        enc = tok([p for p, _ in batch], return_tensors="pt", padding=True).to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        for row, (_, gold) in zip(gen[:, enc["input_ids"].shape[1] :], batch):
            m = re.search(r"-?\d+", tok.decode(row, skip_special_tokens=True).strip())
            correct += int(bool(m) and m.group(0) == gold.strip())
    model.train()
    return round(correct / len(test), 4)


@torch.no_grad()
def load_into(params, src) -> None:
    torch._foreach_copy_(params, src)


def meta_val_suite(model, params, tok, theta, lr: float, wd: float, steps: int = 40) -> dict:
    """Locked protocol on each held-out aux family, starting from theta (restored afterwards)."""
    out, bs = {}, 8
    for fam, (val_adapt, val_test) in aux_tasks.meta_val_splits().items():
        load_into(params, theta)
        torch.manual_seed(0)
        diag = step0_diag(model, tok, val_adapt[:64])
        batches = [[val_adapt[(s * bs + j) % len(val_adapt)] for j in range(bs)] for s in range(steps)]
        losses = adapt(model, params, tok, batches, lr, wd)
        out[fam] = {"post_adapt_accuracy": exact_match(model, tok, val_test),
                    "adapt_losses": {s: losses[s] for s in LOG_STEPS if s < steps},
                    "step0": diag}
    load_into(params, theta)
    fams = list(out.values())
    out["mean"] = {
        "post_adapt_accuracy": round(sum(f["post_adapt_accuracy"] for f in fams) / len(fams), 4),
        "final_loss": round(sum(f["adapt_losses"][steps - 1] for f in fams) / len(fams), 4),
        "step0_loss": round(sum(f["adapt_losses"][0] for f in fams) / len(fams), 4),
        **{f"step0_{k}": round(sum(f["step0"][k] for f in fams) / len(fams), 4) for k in fams[0]["step0"]},
    }
    return out


# ---------------------------------------------------------------------------- subprocess helpers
def run_json(cmd: list[str], key: str) -> dict:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and key != "status":
        sys.stderr.write(proc.stderr[-4000:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    dec = json.JSONDecoder()
    for m in re.finditer(r"^\{", proc.stdout, flags=re.M):
        try:
            obj, _ = dec.raw_decode(proc.stdout[m.start() :])
        except json.JSONDecodeError:
            continue
        if key in obj:
            obj["_wall_s"] = round(time.time() - t0, 1)
            return obj
    sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-4000:])
    raise RuntimeError(f"no JSON with key {key!r} from: {' '.join(cmd)}")


def run_eval(ckpt: str) -> dict:
    log(f"eval_adapt.py --ckpt {ckpt}")
    res = run_json([sys.executable, str(EVAL_SCRIPT), "--ckpt", ckpt], key="post_adapt_accuracy")
    log(f"  -> post_adapt_accuracy={res['post_adapt_accuracy']} ({res['test_correct']}/{res['test_n']}), "
        f"losses={[d['loss'] for d in res['adapt_losses']]}, {res['_wall_s']}s")
    return res


# ---------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["reptile", "reptile_ls"], default="reptile")
    ap.add_argument("--label-smoothing", type=float, default=0.1)  # used by reptile_ls inner loop only
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-steps", type=int, default=300)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--inner-lr", type=float, default=2e-5)  # = locked recipe lr
    ap.add_argument("--weight-decay", type=float, default=0.01)  # = locked recipe wd
    ap.add_argument("--meta-lr", type=float, default=1.0)  # Reptile eps, linearly annealed to 0
    ap.add_argument("--skip-eval", action="store_true", help="exploration: never touch eval_adapt.py")
    ap.add_argument("--metrics-out", default=str(EXP_DIR / "metrics.json"))
    args = ap.parse_args()
    alphas = [float(a) for a in args.alphas.split(",")]
    ls = args.label_smoothing if args.variant == "reptile_ls" else 0.0
    t_start = time.time()
    torch.manual_seed(args.seed)

    # 1. leakage preflight on the exact training stream + meta-val splits
    leak = run_json([sys.executable, str(LEAK_SCRIPT), "--seed", str(args.seed),
                     "--outer-steps", str(args.outer_steps), "--inner-steps", str(args.inner_steps),
                     "--batch-size", str(args.batch_size)], key="status")
    leak.pop("_wall_s", None)
    log(f"leakage preflight: {leak['status']} ({leak['n_aux_samples_audited']} aux samples audited)")
    if leak["status"] != "PASS":
        log(f"ABORT: {leak['failures']}")
        return 2

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32, device_map="cuda")
    model.train()
    params = [p for p in model.parameters()]  # tied embeddings are deduplicated by .parameters()
    with torch.no_grad():
        theta0 = [p.detach().clone() for p in params]
        theta = [p.detach().clone() for p in params]

    # 2. Reptile meta-training
    t0 = time.time()
    curve, fam_counts = [], {}
    window: list[tuple[float, float]] = []
    stream = aux_tasks.training_stream(args.seed, args.outer_steps, args.inner_steps, args.batch_size)
    for t, (fam, batches) in enumerate(stream):
        load_into(params, theta)
        losses = adapt(model, params, tok, batches, args.inner_lr, args.weight_decay, ls)
        eps = args.meta_lr * (1.0 - t / args.outer_steps)
        with torch.no_grad():
            torch._foreach_lerp_(theta, [p.detach() for p in params], eps)
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        window.append((losses[0], losses[-1]))
        if (t + 1) % 50 == 0 or t == 0:
            f0 = sum(a for a, _ in window) / len(window)
            fK = sum(b for _, b in window) / len(window)
            curve.append({"outer_step": t + 1, "eps": round(eps, 4), "inner_loss_first": round(f0, 4),
                          "inner_loss_last": round(fK, 4)})
            log(f"outer {t + 1}/{args.outer_steps} eps={eps:.3f} inner loss {f0:.3f} -> {fK:.3f} "
                f"({time.time() - t0:.0f}s)")
            window = []
    meta_train_s = round(time.time() - t0, 1)

    # 3-4. candidates along the base -> meta-init line, scored on held-out aux families only
    t0 = time.time()
    candidates = []
    with torch.no_grad():
        n0 = math.sqrt(sum(float(y.pow(2).sum()) for y in theta0))
    for a in alphas:
        with torch.no_grad():
            th_a = torch._foreach_lerp(theta0, theta, a)
            d2 = sum(float((x.bfloat16().float() - y).pow(2).sum()) for x, y in zip(th_a, theta0))
        mv = meta_val_suite(model, params, tok, th_a, args.inner_lr, args.weight_decay)
        del th_a
        candidates.append({"alpha": a, "rel_l2_from_base_after_bf16": round(math.sqrt(d2) / n0, 6),
                           "meta_val": mv})
        log(f"alpha={a:.2f}: meta-val mean {mv['mean']}  "
            f"per-family acc {[mv[f]['post_adapt_accuracy'] for f in aux_tasks.META_VAL_FAMILIES]}")
    meta_val_s = round(time.time() - t0, 1)
    best = max(candidates, key=lambda c: (c["meta_val"]["mean"]["post_adapt_accuracy"],
                                          -c["meta_val"]["mean"]["final_loss"]))
    sel_alpha = best["alpha"]
    log(f"selected alpha={sel_alpha} by held-out aux meta-val ({meta_val_s}s)")

    metrics = {
        "experiment": "wsp-ft-02",
        "base_model": BASE_MODEL,
        "method": f"{args.variant}_meta_init+base_interp",
        "gpu": torch.cuda.get_device_name(0),
        "config": vars(args) | {"meta_lr_schedule": "linear_to_0", "inner_label_smoothing": ls,
                                "meta_train_families": sorted(aux_tasks.META_TRAIN_FAMILIES),
                                "meta_val_families": sorted(aux_tasks.META_VAL_FAMILIES),
                                "prompt_wrappers": list(aux_tasks.WRAPPERS)},
        "leakage_check": leak,
        "programming": {"meta_train_wall_s": meta_train_s, "family_counts": fam_counts, "curve": curve},
        "selection": {"rule": "argmax mean held-out-aux post_adapt_accuracy (locked protocol); "
                              "tie -> lower mean final loss; alpha=0 is the base model",
                      "selected_alpha": sel_alpha, "candidates": candidates, "wall_s": meta_val_s},
    }

    if not args.skip_eval:
        # 5. save checkpoints (bf16, outside the synced workspace; tokenizer comes from BASE_MODEL)
        ckpt_root = Path(tempfile.mkdtemp(prefix="wsp-ft-02-"))
        ckpts = {}
        with torch.no_grad():
            sel = torch._foreach_lerp(theta0, theta, sel_alpha)
        for name, src in (("passthrough", theta0), ("programmed", sel)):
            load_into(params, src)
            out = ckpt_root / name
            model.to(torch.bfloat16).save_pretrained(out)
            model.to(torch.float32)
            params = [p for p in model.parameters()]
            ckpts[name] = str(out)
        del model, params, theta, theta0, sel
        torch.cuda.empty_cache()

        # 6. locked evaluation in fresh processes (selected candidate only)
        baseline = run_eval(BASE_MODEL)
        passthrough = run_eval(ckpts["passthrough"])
        programmed = run_eval(ckpts["programmed"])
        metrics |= {
            "eval_adapt_sha256": hashlib.sha256(EVAL_SCRIPT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "baseline": baseline,
            "passthrough_control": passthrough,
            "programmed": programmed | {"alpha": sel_alpha},
            "delta_post_adapt_accuracy": round(programmed["post_adapt_accuracy"] - baseline["post_adapt_accuracy"], 4),
            "delta_final_adapt_loss": round(programmed["adapt_losses"][-1]["loss"]
                                            - baseline["adapt_losses"][-1]["loss"], 4),
        }

    metrics["total_wall_s"] = round(time.time() - t_start, 1)
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.skip_eval:
        log(f"exploration run (eval_adapt.py not run); wrote {args.metrics_out} [{metrics['total_wall_s']}s]")
    else:
        log(f"baseline {metrics['baseline']['post_adapt_accuracy']} -> programmed "
            f"{metrics['programmed']['post_adapt_accuracy']} (alpha={sel_alpha}, delta "
            f"{metrics['delta_post_adapt_accuracy']:+.4f}); wrote {args.metrics_out} [{metrics['total_wall_s']}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
