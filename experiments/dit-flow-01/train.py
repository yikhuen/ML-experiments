"""Multi-resolution rectified-flow MM-DiT training (DESIGN.md §1-§7).

    python experiments/dit-flow-01/train.py                       # real run (default config, time-budgeted)
    python experiments/dit-flow-01/train.py --config smoke --max-steps 30

One optimizer step = 4 micro-steps, one per resolution (512, 256, 128, 64). CLIP text embeddings are computed once
by cache_text.py in a separate process. This process never constructs CLIP.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cache_text import captions_hash  # noqa: E402  (lazy transformers import; does not load CLIP)
from config import RES_ID, RESOLUTIONS, ModelConfig, TrainConfig, get_config, to_jsonable  # noqa: E402
from flow import euler_sample, interpolate, sample_t  # noqa: E402
from model import MMDiT, count_params  # noqa: E402

CACHE_DIR = HERE / "cache"
TEXT_CACHE = CACHE_DIR / "clip_text.pt"
METRICS = HERE / "metrics.json"
LOG_FILE = HERE / "train.log"

_log_fh = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _log_fh is not None:
        _log_fh.write(line + "\n")
        _log_fh.flush()


# --------------------------------------------------------------------------------------------- data (§1)


def build_pixel_cache(imgs, resolutions, device) -> dict[int, torch.Tensor]:
    """All images at all resolutions, uint8 on the GPU. Uses data_loader.resize_to_tensor unchanged."""
    from data_loader import resize_to_tensor

    cache = {}
    for r in resolutions:
        t = torch.stack([resize_to_tensor(im, r) for im in imgs])  # [-1, 1]
        cache[r] = ((t * 0.5 + 0.5) * 255.0).round().clamp(0, 255).to(torch.uint8).to(device)
    return cache


def dequant(u8: torch.Tensor) -> torch.Tensor:
    return u8.float().div(127.5).sub(1.0)


class ResSampler:
    """Independent shuffled sampler per resolution over the train split (drop-last, reshuffle each epoch)."""

    def __init__(self, idx: torch.Tensor, bs: int, seed: int, device):
        assert bs <= len(idx), (bs, len(idx))
        self.idx, self.bs, self.device = idx.cpu(), bs, device
        self.g = torch.Generator().manual_seed(seed)
        self.perm, self.pos, self.epoch = None, 0, 0

    def next(self) -> torch.Tensor:
        if self.perm is None or self.pos + self.bs > len(self.perm):
            self.perm = self.idx[torch.randperm(len(self.idx), generator=self.g)]
            self.pos, self.epoch = 0, self.epoch + 1
        b = self.perm[self.pos : self.pos + self.bs]
        self.pos += self.bs
        return b.to(self.device, non_blocking=True)


# --------------------------------------------------------------------------------------------- text (§2)


class TextCache:
    """GPU-resident cached CLIP outputs. Constants: requires_grad=False, indexed per micro-batch."""

    def __init__(self, d: dict, device):
        L_needed = int(max(d["mask"].sum(1).max(), d["null_mask"].sum(1).max()))
        # Masked keys add nothing to attention, so trimming trailing pads gives identical image outputs.
        # Round the length up to a multiple of 8 so the total sequence (8|img tokens) stays aligned for SDPA.
        L = int(math.ceil(L_needed / 8) * 8)
        self.L, self.L_needed = L, L_needed

        def fit(x: torch.Tensor) -> torch.Tensor:
            if x.shape[1] >= L:
                return x[:, :L]
            pad = torch.zeros((x.shape[0], L - x.shape[1], *x.shape[2:]), dtype=x.dtype)
            return torch.cat([x, pad], dim=1)

        self.tokens = fit(d["tokens"]).float().to(device)
        self.mask = fit(d["mask"]).to(device)
        self.pooled = d["pooled"].float().to(device)
        self.null_tokens = fit(d["null_tokens"]).float().to(device)
        self.null_mask = fit(d["null_mask"]).to(device)
        self.null_pooled = d["null_pooled"].float().to(device)
        for t in (self.tokens, self.pooled, self.null_tokens, self.null_pooled):
            assert not t.requires_grad

    def batch(self, idx: torch.Tensor, drop_p: float = 0.0):
        tok, mask, pooled = self.tokens[idx], self.mask[idx], self.pooled[idx]
        if drop_p > 0:  # CFG dropout against the cached null caption (no re-encoding)
            drop = torch.rand(idx.shape[0], device=idx.device) < drop_p
            tok = torch.where(drop[:, None, None], self.null_tokens, tok)
            mask = torch.where(drop[:, None], self.null_mask, mask)
            pooled = torch.where(drop[:, None], self.null_pooled, pooled)
        return tok, mask, pooled

    def null(self, n: int):
        return (self.null_tokens.expand(n, -1, -1), self.null_mask.expand(n, -1), self.null_pooled.expand(n, -1))


def ensure_text_cache(captions: list[str], ds_name: str) -> dict:
    h = captions_hash(captions)
    if not TEXT_CACHE.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cap_path = CACHE_DIR / "captions.json"
        cap_path.write_text(json.dumps(captions, ensure_ascii=False), encoding="utf-8")
        log(f"text cache missing -> running cache_text.py once in a subprocess ({len(captions)} captions)")
        t0 = time.time()
        subprocess.run(
            [sys.executable, str(HERE / "cache_text.py"), "--captions", str(cap_path), "--out", str(TEXT_CACHE),
             "--ds-name", ds_name],
            check=True,
        )
        log(f"text cache built in {time.time() - t0:.1f}s")
    d = torch.load(TEXT_CACHE, map_location="cpu", weights_only=False)
    if d["meta"]["captions_sha256"] != h:
        raise RuntimeError(
            f"{TEXT_CACHE} was built for different captions (hash mismatch). Refusing to re-encode silently; "
            "delete the cache file and rerun."
        )
    return d


# --------------------------------------------------------------------------------------------- train (§3, §5, §6)


def micro_step_order_ok(tc: TrainConfig) -> None:
    assert sorted(tc.micro_step_order) == sorted(RESOLUTIONS), "each optimizer step must cover every resolution once"


def train_step(model, opt, samplers, pix, text: TextCache, tc: TrainConfig, device, timers=None):
    """One optimizer step: one micro-step per resolution. Each resolution's loss is a mean over its own
    elements and is weighted w_r / sum(w), i.e. 1/4 by default, so every resolution has equal gradient weight."""
    opt.zero_grad(set_to_none=True)
    wsum = sum(tc.loss_weights[r] for r in tc.micro_step_order)
    losses = {}
    for r in tc.micro_step_order:
        if timers is not None:
            timers[r].append([torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)])
            timers[r][-1][0].record()
        idx = samplers[r].next()
        B = idx.shape[0]
        x0 = dequant(pix[r][idx])
        flip = torch.rand(B, device=device) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        tok, mask, pooled = text.batch(idx, tc.cfg_dropout)
        t = sample_t(B, r, device, base=tc.shift_base)
        xt, v = interpolate(x0, torch.randn_like(x0), t)
        res_id = torch.full((B,), RES_ID[r], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xt, t, tok, mask, pooled, res_id)
        loss = F.mse_loss(pred.float(), v)
        (loss * (tc.loss_weights[r] / wsum)).backward()
        losses[r] = loss.detach()
        if timers is not None:
            timers[r][-1][1].record()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
    opt.step()
    return losses, gnorm


@torch.no_grad()
def ema_update(ema, model, decay: float) -> None:
    ep = [p for p in ema.parameters()]
    mp = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(ep, mp, 1.0 - decay)


@torch.no_grad()
def evaluate(model, pix, text: TextCache, val_idx: torch.Tensor, tc: TrainConfig, device) -> dict:
    """Held-out flow loss per resolution at fixed t with fixed noise (same seeds every eval)."""
    out = {}
    for r in RESOLUTIONS:
        x0 = dequant(pix[r][val_idx])
        N = x0.shape[0]
        tok, mask, pooled = text.batch(val_idx, 0.0)
        res_id = torch.full((N,), RES_ID[r], device=device, dtype=torch.long)
        eb = 2 * tc.micro_bs[r]
        per_t = {}
        for ti, tv in enumerate(tc.val_ts):
            g = torch.Generator(device=device).manual_seed(10_000 + 10 * r + ti)
            eps = torch.randn(x0.shape, generator=g, device=device)
            t = torch.full((N,), tv, device=device)
            xt, v = interpolate(x0, eps, t)
            tot = torch.zeros((), device=device)
            for s in range(0, N, eb):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xt[s : s + eb], t[s : s + eb], tok[s : s + eb], mask[s : s + eb],
                                 pooled[s : s + eb], res_id[s : s + eb])
                tot += (pred.float() - v[s : s + eb]).pow(2).mean(dim=(1, 2, 3)).sum()
            per_t[f"{tv:.1f}"] = (tot / N).item()
        out[str(r)] = {"mean": sum(per_t.values()) / len(per_t), "per_t": per_t}
    return out


def lr_at(step: int, tc: TrainConfig) -> float:
    return tc.lr * min(1.0, (step + 1) / max(1, tc.warmup_steps))


def write_metrics(m: dict) -> None:
    tmp = METRICS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(METRICS)


def main() -> int:
    global _log_fh
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default", choices=["default", "smoke"])
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None, help="training-loop wall-clock budget (s)")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--no-samples", action="store_true")
    args = ap.parse_args()

    mc, tc = get_config(args.config)
    if args.max_steps is not None:
        tc.max_steps = args.max_steps
    if args.time_budget is not None:
        tc.time_budget_s = args.time_budget
    if args.eval_every is not None:
        tc.eval_every = args.eval_every
    micro_step_order_ok(tc)

    _log_fh = open(LOG_FILE, "w", encoding="utf-8")
    job_t0 = time.time()
    assert torch.cuda.is_available(), "train.py expects a CUDA GPU (run via scripts/run_gpu.py)"
    device = torch.device("cuda")
    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Never fall back to the O(N^2)-memory math kernel at 4096+ tokens; fail loudly instead.
    torch.backends.cuda.enable_math_sdp(False)
    log(f"config={args.config} gpu={torch.cuda.get_device_name()} torch={torch.__version__}")

    metrics: dict = {"status": "starting", "config_name": args.config, "model_config": to_jsonable(mc),
                     "train_config": to_jsonable(tc)}

    # ---- data (§1)
    from data_loader import load_captioned_images

    t0 = time.time()
    imgs, caps, ds_name = load_captioned_images(max_samples=tc.max_samples)
    native_min = [min(im.size) for im in imgs]
    log(f"loaded {len(imgs)} images from {ds_name} in {time.time() - t0:.1f}s (native min side {min(native_min)})")
    t0 = time.time()
    pix = build_pixel_cache(imgs, RESOLUTIONS, device)
    log(f"pixel cache built in {time.time() - t0:.1f}s: "
        + ", ".join(f"{r}px {tuple(pix[r].shape)}" for r in RESOLUTIONS)
        + f" ({sum(p.numel() for p in pix.values()) / 1e6:.0f} MB uint8)")
    del imgs
    upsampled = {str(r): sum(n < r for n in native_min) / len(native_min) for r in RESOLUTIONS}

    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(caps), generator=g)
    val_idx, train_idx = perm[: tc.n_val], perm[tc.n_val :]

    # ---- text cache (§2): built once, before the loop, outside this process
    t0 = time.time()
    text = TextCache(ensure_text_cache(caps, ds_name), device)
    text_cache_s = time.time() - t0
    log(f"text cache ready: {tuple(text.tokens.shape)} (trimmed 77 -> {text.L}, longest caption {text.L_needed} tok)")

    metrics.update({
        "dataset": ds_name, "n_images": len(caps), "n_train": len(train_idx), "n_val": len(val_idx),
        "data": {"native_min_side": min(native_min), "upsampled_fraction": upsampled,
                 "text_tokens_kept": text.L, "longest_caption_tokens": text.L_needed},
    })

    # ---- model / optim (§4, §6)
    model = MMDiT(mc).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    n_params = count_params(model)
    log(f"MMDiT params: {n_params / 1e6:.1f}M (dim={mc.dim} depth={mc.depth} heads={mc.heads} patch={mc.patch})")
    metrics["n_params"] = n_params
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, betas=tc.betas, weight_decay=tc.weight_decay, fused=True)
    fwd_model = torch.compile(model, dynamic=False) if tc.compile else model

    samplers = {r: ResSampler(train_idx, tc.micro_bs[r], seed=tc.seed * 1000 + r, device=device) for r in RESOLUTIONS}
    val_idx_d = val_idx.to(device)

    train_curve, val_curve = [], []
    timers = {r: [] for r in RESOLUTIONS}
    micro_ms = {r: [] for r in RESOLUTIONS}
    acc = {r: torch.zeros((), device=device) for r in RESOLUTIONS}
    acc_gn = torch.zeros((), device=device)
    acc_n = 0

    def run_eval(step: int, train_time: float) -> None:
        t_e = time.time()
        res = evaluate(model, pix, text, val_idx_d, tc, device)
        val_curve.append({"step": step, "train_time_s": round(train_time, 2), "val": res})
        log(f"eval step {step}: val " + " ".join(f"{r}px={res[str(r)]['mean']:.4f}" for r in RESOLUTIONS)
            + f" ({time.time() - t_e:.1f}s)")

    metrics["status"] = "running"
    run_eval(0, 0.0)
    write_metrics({**metrics, "train_curve": train_curve, "val_curve": val_curve})

    log(f"training: max_steps={tc.max_steps} time_budget={tc.time_budget_s:.0f}s, micro-steps/step="
        f"{len(tc.micro_step_order)} order={tc.micro_step_order} micro_bs={tc.micro_bs}")
    train_time, step = 0.0, 0
    seg_t0 = time.time()
    seg_step0 = 0
    while step < tc.max_steps and train_time + (time.time() - seg_t0) < tc.time_budget_s:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, tc)
        losses, gn = train_step(fwd_model, opt, samplers, pix, text, tc, device, timers=timers)
        ema_update(ema, model, min(tc.ema_decay, (1 + step) / (10 + step)))
        step += 1
        for r in RESOLUTIONS:
            acc[r] += losses[r]
        acc_gn += gn
        acc_n += 1

        if step % tc.log_every == 0 or step == tc.max_steps:
            torch.cuda.synchronize()
            seg_time = time.time() - seg_t0
            sps = (step - seg_step0) / seg_time
            for r in RESOLUTIONS:
                micro_ms[r].extend(a.elapsed_time(b) for a, b in timers[r])
                timers[r].clear()
            per_res = {str(r): (acc[r] / acc_n).item() for r in RESOLUTIONS}
            wsum = sum(tc.loss_weights.values())
            total = sum(tc.loss_weights[r] * per_res[str(r)] for r in RESOLUTIONS) / wsum
            train_curve.append({"step": step, "train_time_s": round(train_time + seg_time, 2),
                                "lr": lr_at(step - 1, tc), "loss": total, "loss_per_res": per_res,
                                "grad_norm": (acc_gn / acc_n).item(), "steps_per_sec": sps})
            if step % (tc.log_every * 4) == 0 or step == tc.log_every:
                log(f"step {step:5d} loss {total:.4f} | " + " ".join(f"{r}:{per_res[str(r)]:.4f}" for r in RESOLUTIONS)
                    + f" | gn {train_curve[-1]['grad_norm']:.3f} | {sps:.2f} it/s")
            for r in RESOLUTIONS:
                acc[r].zero_()
            acc_gn.zero_()
            acc_n = 0
            train_time += seg_time
            seg_t0, seg_step0 = time.time(), step
            if step % tc.eval_every == 0:
                run_eval(step, train_time)
                write_metrics({**metrics, "steps": step, "train_curve": train_curve, "val_curve": val_curve})
                seg_t0 = time.time()  # exclude eval time from training throughput

    torch.cuda.synchronize()
    train_time += time.time() - seg_t0
    for r in RESOLUTIONS:
        micro_ms[r].extend(a.elapsed_time(b) for a, b in timers[r])
    stop_reason = "max_steps" if step >= tc.max_steps else "time_budget"
    log(f"stopped at step {step} ({stop_reason}) after {train_time:.1f}s of training")

    if not val_curve or val_curve[-1]["step"] != step:
        run_eval(step, train_time)
    t_e = time.time()
    val_ema = evaluate(ema, pix, text, val_idx_d, tc, device)
    log("final EMA val: " + " ".join(f"{r}px={val_ema[str(r)]['mean']:.4f}" for r in RESOLUTIONS)
        + f" ({time.time() - t_e:.1f}s)")

    throughput = {}
    for r in RESOLUTIONS:
        ms = sorted(micro_ms[r][len(micro_ms[r]) // 10 :])  # drop first 10% (warmup / allocator)
        med = ms[len(ms) // 2] if ms else float("nan")
        bs = tc.micro_bs[r]
        tokens = bs * ((r // mc.patch) ** 2 + text.L)
        throughput[str(r)] = {"micro_bs": bs, "median_ms_per_micro_step": med,
                              "img_per_s": bs / (med / 1e3), "tokens_per_s": tokens / (med / 1e3)}

    # ---- samples (§7): EMA, Euler 50 steps, CFG 4.0 on held-out captions
    samples = {}
    if not args.no_samples:
        from torchvision.utils import save_image

        (HERE / "samples").mkdir(exist_ok=True)
        t_s = time.time()
        n = tc.n_sample_prompts
        sidx = val_idx_d[:n]
        cond = text.batch(sidx, 0.0)
        for r in RESOLUTIONS:
            gs = torch.Generator(device=device).manual_seed(777 + r)
            noise = torch.randn((n, 3, r, r), generator=gs, device=device)
            x = euler_sample(ema, noise, torch.full((n,), RES_ID[r], device=device, dtype=torch.long), cond,
                             text.null(n), r, steps=tc.sample_steps, cfg=tc.cfg_scale, base=tc.shift_base)
            save_image((x.clamp(-1, 1) + 1) / 2, HERE / "samples" / f"final_{r}.png", nrow=n)
            ref = dequant(pix[r][sidx])
            samples[str(r)] = {"mean": x.mean().item(), "std": x.std().item(), "frac_clipped": (x.abs() > 1).float().mean().item(),
                               "ref_mean": ref.mean().item(), "ref_std": ref.std().item()}
        samples["prompts"] = [caps[i] for i in val_idx[:n].tolist()]
        log(f"samples written to samples/ in {time.time() - t_s:.1f}s")

    clip_loaded = sorted(m for m in sys.modules if m.startswith("transformers.models.clip"))
    if clip_loaded:
        raise RuntimeError(f"CLIP modules were imported in the training process: {clip_loaded}")

    metrics.update({
        "status": "complete",
        "steps": step,
        "micro_steps": step * len(tc.micro_step_order),
        "stop_reason": stop_reason,
        "train_time_s": train_time,
        "steps_per_sec": step / train_time,
        "micro_steps_per_sec": step * len(tc.micro_step_order) / train_time,
        "images_per_step": sum(tc.micro_bs.values()),
        "throughput_per_res": throughput,
        "val_final_raw": val_curve[-1]["val"],
        "val_final_ema": val_ema,
        "val_initial": val_curve[0]["val"],
        "samples": samples,
        "clip_loaded_in_train_process": False,
        "text_cache_load_s": text_cache_s,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "job_wall_s": time.time() - job_t0,
        "train_curve": train_curve,
        "val_curve": val_curve,
    })
    write_metrics(metrics)
    log(f"done: {step} steps, {metrics['steps_per_sec']:.3f} steps/s, peak mem {metrics['peak_mem_gb']:.1f} GB, "
        f"job wall {metrics['job_wall_s']:.0f}s -> {METRICS.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
