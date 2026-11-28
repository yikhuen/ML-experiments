"""Weight-space programming for wsp-ft-02: Reptile meta-initialization of Qwen2.5-0.5B.

Meta-trains on auxiliary symbolic task families (aux_tasks.py) that are disjoint from
eval_adapt.py's held-out families, so that the locked 40-step SFT recipe adapts faster.

Pipeline (single H100 run):
  1. Leakage preflight: runs check_leakage.py (subprocess) on the exact training config; aborts on FAIL.
  2. Reptile (Nichol et al., 2018): for each outer step, sample one aux family, run K inner steps
     of the *locked recipe* (AdamW lr 2e-5, wd 0.01, bs 8, grad-clip 1.0, bf16 autocast, fp32
     master weights, fresh optimizer), then theta <- theta + eps_t * (phi - theta), with eps_t
     linearly annealed from --meta-lr to 0.
  3. Diagnostic: locked-style adaptation on a held-out *aux* family (list_range) for base vs programmed.
  4. Saves bf16 checkpoints (base passthrough control + programmed) to a temp dir outside the workspace.
  5. Runs the unmodified eval_adapt.py in fresh subprocesses on base / passthrough / programmed.
  6. Writes experiments/wsp-ft-02/metrics.json.

This file never imports eval_adapt.py; it only executes it as a subprocess on finished checkpoints.
Hyperparameters are fixed a priori and are NOT tuned on eval_adapt.py's test accuracy.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))
import aux_tasks  # noqa: E402

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
EVAL_SCRIPT = EXP_DIR / "eval_adapt.py"
LEAK_SCRIPT = EXP_DIR / "check_leakage.py"


def log(msg: str) -> None:
    print(f"[program_weights {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- recipe pieces
def sft_loss(model, tok, batch: list[tuple[str, str]]) -> torch.Tensor:
    """Same masking/loss as the locked recipe: left-padded, prompt+pad tokens masked."""
    fulls = [p + a + tok.eos_token for p, a in batch]
    p_lens = [len(tok.encode(p, add_special_tokens=False)) for p, _ in batch]
    enc = tok(fulls, return_tensors="pt", padding=True).to("cuda")
    labels = enc["input_ids"].clone()
    pad_lens = (enc["attention_mask"] == 0).sum(dim=1).tolist()
    for i, (pl, pad) in enumerate(zip(p_lens, pad_lens)):
        labels[i, : pad + pl] = -100
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return model(**enc, labels=labels).loss


def adapt(model, params, tok, batches, lr: float, wd: float) -> list[float]:
    """K steps of the locked recipe with a fresh AdamW (fp32 master weights, clip 1.0)."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=True)
    losses = []
    for batch in batches:
        loss = sft_loss(model, tok, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.detach())
    del opt
    return [round(float(x), 4) for x in torch.stack(losses).cpu()]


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


def meta_val(model, params, tok, theta, steps: int, lr: float, wd: float) -> dict:
    """Locked-style adaptation on the held-out aux family (diagnostic; not eval_adapt.py data)."""
    val_adapt, val_test = aux_tasks.meta_val_splits()
    load_into(params, theta)
    torch.manual_seed(0)
    bs = 8
    batches = [[val_adapt[(s * bs + j) % len(val_adapt)] for j in range(bs)] for s in range(steps)]
    pre = exact_match(model, tok, val_test)
    losses = adapt(model, params, tok, batches, lr, wd)
    post = exact_match(model, tok, val_test)
    load_into(params, theta)
    return {"family": aux_tasks.META_VAL_FAMILY, "steps": steps, "pre_adapt_accuracy": pre,
            "post_adapt_accuracy": post, "loss_first": losses[0], "loss_last": losses[-1]}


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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-steps", type=int, default=300)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--inner-lr", type=float, default=2e-5)  # = locked recipe lr
    ap.add_argument("--weight-decay", type=float, default=0.01)  # = locked recipe wd
    ap.add_argument("--meta-lr", type=float, default=1.0)  # Reptile eps, linearly annealed to 0
    ap.add_argument("--meta-val-steps", type=int, default=20)
    ap.add_argument("--metrics-out", default=str(EXP_DIR / "metrics.json"))
    args = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(args.seed)

    # 1. leakage preflight on the exact training stream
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

    # 3a. diagnostic on base
    t0 = time.time()
    mv_base = meta_val(model, params, tok, theta0, args.meta_val_steps, args.inner_lr, args.weight_decay)
    log(f"meta-val base: {mv_base} ({time.time() - t0:.1f}s)")

    # 2. Reptile meta-training
    t0 = time.time()
    curve, fam_counts = [], {}
    window: list[tuple[float, float]] = []
    stream = aux_tasks.training_stream(args.seed, args.outer_steps, args.inner_steps, args.batch_size)
    for t, (fam, batches) in enumerate(stream):
        load_into(params, theta)
        losses = adapt(model, params, tok, batches, args.inner_lr, args.weight_decay)
        eps = args.meta_lr * (1.0 - t / args.outer_steps)
        with torch.no_grad():
            torch._foreach_lerp_(theta, [p.detach() for p in params], eps)
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        window.append((losses[0], losses[-1]))
        if (t + 1) % 25 == 0 or t == 0:
            f0 = sum(a for a, _ in window) / len(window)
            fK = sum(b for _, b in window) / len(window)
            curve.append({"outer_step": t + 1, "eps": round(eps, 4), "inner_loss_first": round(f0, 4),
                          "inner_loss_last": round(fK, 4)})
            log(f"outer {t + 1}/{args.outer_steps} eps={eps:.3f} inner loss {f0:.3f} -> {fK:.3f} "
                f"({time.time() - t0:.0f}s)")
            window = []
    meta_train_s = round(time.time() - t0, 1)

    # 3b. diagnostic on programmed
    mv_prog = meta_val(model, params, tok, theta, args.meta_val_steps, args.inner_lr, args.weight_decay)
    log(f"meta-val programmed: {mv_prog}")

    # weight-delta stats as the eval will see them (bf16 load)
    with torch.no_grad():
        d2 = sum(float((th.bfloat16().float() - t0_).pow(2).sum()) for th, t0_ in zip(theta, theta0))
        n2 = sum(float(t0_.pow(2).sum()) for t0_ in theta0)
        survived = sum(int((th.bfloat16().float() != t0_).sum()) for th, t0_ in zip(theta, theta0))
        numel = sum(t0_.numel() for t0_ in theta0)
    delta = {"rel_l2_after_bf16": round(math.sqrt(d2 / n2), 6),
             "frac_elements_changed_after_bf16": round(survived / numel, 4)}
    log(f"weight delta: {delta}")

    # 4. save checkpoints (bf16, outside the synced workspace; tokenizer comes from BASE_MODEL)
    ckpt_root = Path(tempfile.mkdtemp(prefix="wsp-ft-02-"))
    ckpts = {}
    for name, src in (("passthrough", theta0), ("programmed", theta)):
        load_into(params, src)
        out = ckpt_root / name
        model.to(torch.bfloat16).save_pretrained(out)
        model.to(torch.float32)
        params = [p for p in model.parameters()]
        ckpts[name] = str(out)
    del model, params, theta, theta0
    torch.cuda.empty_cache()

    # 5. locked evaluation in fresh processes
    baseline = run_eval(BASE_MODEL)
    passthrough = run_eval(ckpts["passthrough"])
    programmed = run_eval(ckpts["programmed"])

    # 6. metrics
    eval_sha = hashlib.sha256(EVAL_SCRIPT.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # LF-normalized
    metrics = {
        "experiment": "wsp-ft-02",
        "base_model": BASE_MODEL,
        "method": "reptile_meta_init_disjoint_aux",
        "gpu": torch.cuda.get_device_name(0),
        "eval_adapt_sha256": eval_sha,
        "config": vars(args) | {"meta_lr_schedule": "linear_to_0",
                                "meta_train_families": sorted(aux_tasks.META_TRAIN_FAMILIES),
                                "prompt_wrappers": list(aux_tasks.WRAPPERS)},
        "leakage_check": leak,
        "programming": {"meta_train_wall_s": meta_train_s, "family_counts": fam_counts,
                        "curve": curve, "weight_delta": delta,
                        "meta_val_heldout_aux": {"base": mv_base, "programmed": mv_prog}},
        "baseline": baseline,
        "passthrough_control": passthrough,
        "programmed": programmed,
        "delta_post_adapt_accuracy": round(programmed["post_adapt_accuracy"] - baseline["post_adapt_accuracy"], 4),
        "delta_final_adapt_loss": round(programmed["adapt_losses"][-1]["loss"] - baseline["adapt_losses"][-1]["loss"], 4),
        "total_wall_s": round(time.time() - t_start, 1),
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    log(f"baseline {baseline['post_adapt_accuracy']} -> programmed {programmed['post_adapt_accuracy']} "
        f"(delta {metrics['delta_post_adapt_accuracy']:+.4f}); wrote {args.metrics_out} "
        f"[{metrics['total_wall_s']}s total]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
