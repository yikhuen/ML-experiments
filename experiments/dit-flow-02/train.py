"""Multi-resolution rectified-flow MMDiT trainer (DESIGN.md).

Single-GPU smoke config by default:  python experiments/dit-flow-02/train.py
Writes experiments/dit-flow-02/metrics.json.

Fail-closed policy (DESIGN.md §8): refuses multi-process launches (the distributed path is not
implemented/validated), no dataset fallback, stale text cache -> abort, non-finite loss -> abort.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DIFFUSERS_PIN = "diffusers==0.43.0"
VAE_ID = "stabilityai/sd-vae-ft-ema"
VAE_REVISION = "f04b2c4b98319346dad8c65879f680b1997b204a"
VAE_LICENSE = "mit"
VAE_FACTOR = 8


@dataclass
class TrainConfig:
    name: str = "smoke"
    resolutions: tuple = (64, 128, 256, 512)
    bucket_weights: tuple = (0.25, 0.25, 0.25, 0.25)
    eligibility_tolerance: float = 0.1
    token_budget: int = 16384  # sequence tokens (img + nominal 77 text) per micro-batch -> batch sizes
    text_len: int = 77  # nominal CLIP context used for budgeting (keeps batch sizes corpus-independent)
    text_trim_multiple: int = 8  # compute only up to the longest real caption, rounded up to this
    grad_accum: int = 4
    # model
    dim: int = 384
    depth: int = 8
    heads: int = 6
    patch: int = 2
    # optim
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    caption_dropout: float = 0.1
    # schedule / budget
    max_steps: int = 2500
    train_time_budget_s: float = 660.0  # guard only
    total_time_budget_s: float = 840.0  # guard: worker hard-kills at 900s; leave room for final eval + dump
    log_every: int = 10
    val_every: int = 250
    # validation
    val_size: int = 64
    val_draws: int = 4
    seed: int = 0
    hflip_aug: bool = True
    compile: bool = True
    grad_check_step: int = 20  # fail closed if any parameter (e.g. a block's text stream) gets no gradient
    val_t_grid: int = 8  # shared uniform-t grid for cross-resolution comparison
    allow_pip_bootstrap: bool = True  # smoke only; production images must ship pinned deps
    epochs_warn: float = 50.0
    extra: dict = field(default_factory=dict)


CONFIGS = {"smoke": TrainConfig()}


# --------------------------------------------------------------------------------------------- utils
def ensure_diffusers(allow_bootstrap: bool):
    try:
        import diffusers  # noqa: F401
    except ImportError:
        if not allow_bootstrap:
            raise RuntimeError(f"diffusers not installed; production images must ship {DIFFUSERS_PIN}")
        print(f"[setup] installing pinned {DIFFUSERS_PIN}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", DIFFUSERS_PIN])
        importlib.invalidate_caches()
    import diffusers

    return diffusers.__version__


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _C:
            def __enter__(self):
                torch.cuda.synchronize()
                self.s = time.perf_counter()

            def __exit__(self, *a):
                torch.cuda.synchronize()
                timer.t[name] = round(time.perf_counter() - self.s, 3)

        return _C()


class BucketSampler:
    """Per-bucket epoch permutation; state = (epoch, pos) so resume is exact."""

    def __init__(self, n: int, batch: int, seed: int, bucket: int, device):
        assert batch <= n, f"bucket {bucket}: batch {batch} > pool {n}"
        self.n, self.batch, self.seed, self.bucket, self.device = n, batch, seed, bucket, device
        self.epoch, self.pos = 0, 0
        self._perm = self._make_perm()

    def _make_perm(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.bucket * 7919 + self.epoch)
        return torch.randperm(self.n, generator=g).to(self.device)

    def next(self):
        if self.pos + self.batch > self.n:
            self.epoch += 1
            self.pos = 0
            self._perm = self._make_perm()
        idx = self._perm[self.pos : self.pos + self.batch]
        self.pos += self.batch
        return idx

    def epochs_seen(self, samples: int) -> float:
        return samples / self.n

    def state(self):
        return {"epoch": self.epoch, "pos": self.pos}


def bucket_for(seed: int, step: int, k: int, weights) -> int:
    """Identical on every rank: depends only on (seed, step, micro-step)."""
    return int(np.random.default_rng([seed, step, k]).choice(len(weights), p=np.asarray(weights)))


def bucket_schedule(seed: int, steps: int, accum: int, weights) -> np.ndarray:
    """[steps, accum] bucket ids, precomputed once (same values as bucket_for)."""
    return np.array([[bucket_for(seed, s, k, weights) for k in range(accum)] for s in range(steps)])


def approx_train_flops(n_params_dense: int, n_tokens: int, layers: int, dim: int, seq: int, batch: int) -> float:
    """6*N*T for dense layers + 12*L*d*S^2*B for attention (fwd+bwd)."""
    return 6.0 * n_params_dense * n_tokens + 12.0 * layers * dim * seq * seq * batch


def lr_at(step: int, cfg: TrainConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "embed" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="smoke", choices=sorted(CONFIGS))
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--time-budget", type=float)
    ap.add_argument("--metrics", default=str(HERE / "metrics.json"))
    args = ap.parse_args()
    cfg = copy.deepcopy(CONFIGS[args.config])
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.time_budget is not None:
        cfg.train_time_budget_s = args.time_budget

    # ---- fail-closed launch checks
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1:
        raise SystemExit(
            f"WORLD_SIZE={world}: the distributed (FSDP/DDP) path is not implemented or validated. "
            "Refusing to launch (DESIGN.md §8)."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to fall back to CPU.")
    assert abs(sum(cfg.bucket_weights) - 1.0) < 1e-6 and len(cfg.bucket_weights) == len(cfg.resolutions)

    t_start = time.perf_counter()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    timer = Timer()
    metrics: dict = {"status": "running", "config": asdict(cfg)}
    metrics_path = Path(args.metrics)

    def dump():
        metrics_path.write_text(json.dumps(metrics, indent=1))

    # local imports (sibling modules)
    from data_loader import SMOKE_DATASET, build_bucket_pixels, load_captioned_images
    import text_cache as tc
    from flow import euler_sample, flow_loss, num_image_tokens, resolution_shift, sample_t
    from model import DiTConfig, MMDiT

    with timer("deps"):
        diffusers_ver = ensure_diffusers(cfg.allow_pip_bootstrap)
    import transformers

    metrics["env"] = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "diffusers": diffusers_ver,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }

    # ---- data
    with timer("load_dataset"):
        imgs, caps, prov = load_captioned_images(SMOKE_DATASET)
    n = len(imgs)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    val_ids, train_ids = sorted(perm[: cfg.val_size]), sorted(perm[cfg.val_size :])
    assert not set(val_ids) & set(train_ids)
    metrics["provenance"] = {
        **prov,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "split": "held-out by image, seeded randperm",
        "vae": {"id": VAE_ID, "revision": VAE_REVISION, "license": VAE_LICENSE},
        "text_encoder": {"id": tc.CLIP_ID, "revision": tc.CLIP_REVISION, "frozen": True},
        "warning": "smoke dataset is non-commercial (CC BY-NC-SA 4.0) and depicts third-party IP",
    }

    # ---- text cache (once, before the loop); CLIP deleted afterwards
    with timer("text_cache"):
        cache = tc.build_text_cache(caps, dev, cache_dir=None)
    clip_calls_before_loop = tc.ENCODER_FORWARD_CALLS

    # ---- VAE latents per bucket (encoded once; VAE kept only for the end-of-run sampler check)
    from diffusers import AutoencoderKL

    with timer("vae_load"):
        vae = AutoencoderKL.from_pretrained(VAE_ID, revision=VAE_REVISION).to(dev).eval()
        vae.requires_grad_(False)
    sf = vae.config.scaling_factor

    @torch.no_grad()
    def encode(pix: torch.Tensor, bs: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(pix), bs):
            out.append(vae.encode(pix[i : i + bs]).latent_dist.mean * sf)
        return torch.cat(out)

    R = cfg.resolutions
    train_lat, train_cap, val_lat, val_cap, trsub_lat, trsub_cap = {}, {}, {}, {}, {}, {}
    with timer("pixels_and_latents"):
        for split_ids, is_train in ((train_ids, True), (val_ids, False)):
            buckets = build_bucket_pixels([imgs[i] for i in split_ids], R, dev, cfg.eligibility_tolerance)
            ids_t = torch.tensor(split_ids, device=dev)
            for r in R:
                pix, local = buckets[r]
                src = ids_t[local]
                lat = encode(pix)
                cap = cache.sample_to_idx[src]
                if is_train:
                    trsub_lat[r], trsub_cap[r] = lat[: cfg.val_size], cap[: cfg.val_size]
                    if cfg.hflip_aug:
                        lat = torch.cat([lat, encode(pix.flip(-1))])
                        cap = torch.cat([cap, cap])
                    train_lat[r], train_cap[r] = lat, cap
                else:
                    val_lat[r], val_cap[r] = lat, cap
                del pix
            del buckets
        torch.cuda.empty_cache()
    del imgs

    # ---- buckets: token-budget micro-batch sizes, shifts, samplers
    bucket_info = {}
    samplers = []
    for b, r in enumerate(R):
        n_img = num_image_tokens(r, VAE_FACTOR, cfg.patch)
        seq = n_img + cfg.text_len
        bs = max(1, round(cfg.token_budget / seq))  # nearest, not floor: floor gave 512px only 94% of budget
        bucket_info[r] = {
            "latent": list(train_lat[r].shape[1:]),
            "image_tokens": n_img,
            "seq_len": seq,
            "micro_batch": bs,
            "tokens_per_microbatch": bs * seq,
            "budget_fraction": round(bs * seq / cfg.token_budget, 4),
            "timestep_shift": resolution_shift(r, 256, VAE_FACTOR, cfg.patch),
            "eligible_train_images": int(len(train_cap[r]) // (2 if cfg.hflip_aug else 1)),
            "train_pool_with_flips": int(len(train_cap[r])),
            "eligible_val_images": int(len(val_cap[r])),
            "latent_std": round(train_lat[r].float().std().item(), 4),
        }
        samplers.append(BucketSampler(len(train_cap[r]), bs, cfg.seed, b, dev))
    metrics["buckets"] = bucket_info

    # ---- model / optimizer / EMA
    mcfg = DiTConfig(in_ch=4, patch=cfg.patch, dim=cfg.dim, depth=cfg.depth, heads=cfg.heads, n_res=len(R))
    model = MMDiT(mcfg).to(dev)
    grids = [(r // VAE_FACTOR // cfg.patch,) * 2 for r in R]
    model.prepare_rope(grids, dev)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    n_params = sum(p.numel() for p in model.parameters())
    n_dense = n_params - model.res_embed.weight.numel()
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=cfg.betas, fused=True)
    metrics["model"] = {**asdict(mcfg), "params": n_params, "params_M": round(n_params / 1e6, 2)}

    # ---- trim text padding. Exactly equivalent: CLIP is causal (real-token features never see padding),
    # padded keys are masked in every block, and padded positions' outputs are discarded.
    real_len = int(cache.mask.sum(1).max().item())
    L_txt = min(cfg.text_len, -(-real_len // cfg.text_trim_multiple) * cfg.text_trim_multiple)
    assert not cache.mask[:, L_txt:].any()
    with torch.no_grad():  # self-test on a randomly perturbed copy (adaLN-Zero init would make it vacuous)
        probe = copy.deepcopy(model).float()
        for prm in probe.parameters():
            prm.add_(torch.randn_like(prm) * 0.02)
        r0, nb0 = R[0], 8
        ci = torch.cat([train_cap[r0][: nb0 - 1], torch.tensor([cache.null_idx], device=dev)])
        x = torch.randn(nb0, *train_lat[r0].shape[1:], device=dev)
        tt, ridx0 = torch.rand(nb0, device=dev), torch.zeros(nb0, dtype=torch.long, device=dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        full = probe(x, tt, cache.tok[ci].float(), cache.mask[ci], cache.pooled[ci].float(), ridx0)
        trim = probe(x, tt, cache.tok[ci, :L_txt].float(), cache.mask[ci, :L_txt], cache.pooled[ci].float(), ridx0)
        torch.backends.cuda.matmul.allow_tf32 = True
        trim_err = ((full - trim).abs().max() / full.abs().max()).item()
        del probe
    if trim_err > 1e-4:
        raise SystemExit(f"text-trim equivalence self-test failed: rel err {trim_err:.2e}")
    cache.tok = cache.tok[:, :L_txt].contiguous()
    cache.mask = cache.mask[:, :L_txt].contiguous()
    for r in R:
        bi = bucket_info[r]
        bi["seq_len_compute"] = bi["image_tokens"] + L_txt
        bi["approx_flops_per_microstep"] = approx_train_flops(
            n_dense, bi["micro_batch"] * bi["seq_len_compute"], cfg.depth, cfg.dim, bi["seq_len_compute"],
            bi["micro_batch"])
    metrics["text_trim"] = {"max_real_tokens": real_len, "compute_len": L_txt, "nominal_len": cfg.text_len,
                            "equivalence_rel_err_fp32": trim_err}

    fwd = model
    if cfg.compile:
        for knob in ("recompile_limit", "cache_size_limit"):  # name differs across torch versions
            if hasattr(torch._dynamo.config, knob):
                setattr(torch._dynamo.config, knob, max(16, getattr(torch._dynamo.config, knob)))
        fwd = torch.compile(model, dynamic=False)
        with timer("compile_warmup"):  # one fwd+bwd per bucket shape so compile time isn't counted as training
            for b, r in enumerate(R):
                bs = bucket_info[r]["micro_batch"]
                ci = train_cap[r][:bs]
                x0w = train_lat[r][:bs]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lw = flow_loss(fwd, x0w, torch.rand(bs, device=dev), torch.randn_like(x0w),
                                   cache.tok[ci], cache.mask[ci], cache.pooled[ci],
                                   torch.full((bs,), b, device=dev, dtype=torch.long)).mean()
                lw.backward()
            opt.zero_grad(set_to_none=True)
    from torch._dynamo.utils import counters as dynamo_counters

    graphs_after_warmup = dynamo_counters["stats"]["unique_graphs"]
    print(f"[setup] params={n_params/1e6:.1f}M text_len {cfg.text_len}->{L_txt} (err {trim_err:.1e}) buckets="
          + ", ".join(f"{r}px:bs{bucket_info[r]['micro_batch']}" for r in R), flush=True)

    null = (cache.tok[cache.null_idx : cache.null_idx + 1], cache.mask[cache.null_idx : cache.null_idx + 1],
            cache.pooled[cache.null_idx : cache.null_idx + 1])

    def cond(ci):
        return cache.tok[ci], cache.mask[ci], cache.pooled[ci]

    # ---- fixed validation noise/timesteps (identical across evaluations)
    eval_sets = {"val": (val_lat, val_cap), "train_subset": (trsub_lat, trsub_cap)}
    t_grid = (torch.arange(cfg.val_t_grid, device=dev) + 0.5) / cfg.val_t_grid  # same t for every resolution
    eps_grid = {}
    g = torch.Generator(device=dev).manual_seed(cfg.seed + 54321)
    for r in R:
        eps_grid[r] = torch.randn((cfg.val_t_grid, *val_lat[r].shape), device=dev, generator=g)
    eval_noise = {}
    for split, (lat_d, _) in eval_sets.items():
        g = torch.Generator(device=dev).manual_seed(cfg.seed + 12345)
        eval_noise[split] = {}
        for r in R:
            s = resolution_shift(r, 256, VAE_FACTOR, cfg.patch)
            N = len(lat_d[r])
            ts = torch.stack([sample_t(N, s, dev, g) for _ in range(cfg.val_draws)])
            eps = torch.randn((cfg.val_draws, *lat_d[r].shape), device=dev, generator=g)
            eval_noise[split][r] = (ts, eps)

    @torch.no_grad()
    def _loss_over(net, b, r, lat, capi, ts, eps, uncond=False):
        bs = bucket_info[r]["micro_batch"]
        tot, cnt = 0.0, 0
        for d in range(len(ts)):
            for i in range(0, len(lat), bs):
                x0 = lat[i : i + bs]
                ci = capi[i : i + bs]
                if uncond:
                    ci = torch.full_like(ci, cache.null_idx)
                tok, mask, pooled = cond(ci)
                ridx = torch.full((len(x0),), b, device=dev, dtype=torch.long)
                td = ts[d, i : i + bs] if ts.ndim == 2 else ts[d].expand(len(x0))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l = flow_loss(net, x0, td, eps[d, i : i + bs], tok, mask, pooled, ridx)
                tot += l.sum().item()
                cnt += len(l)
        return round(tot / cnt, 6)

    @torch.no_grad()
    def evaluate_extra(net) -> dict:
        """Cross-res comparable (shared uniform t grid) + conditioning gap (uncond - cond) on val."""
        net.eval()
        out = {"val_uniform_t": {}, "val_uniform_t_uncond": {}, "text_conditioning_gap": {}}
        for b, r in enumerate(R):
            c_ = _loss_over(net, b, r, val_lat[r], val_cap[r], t_grid, eps_grid[r])
            u_ = _loss_over(net, b, r, val_lat[r], val_cap[r], t_grid, eps_grid[r], uncond=True)
            out["val_uniform_t"][str(r)] = c_
            out["val_uniform_t_uncond"][str(r)] = u_
            out["text_conditioning_gap"][str(r)] = round(u_ - c_, 6)
        net.train()
        return out

    @torch.no_grad()
    def evaluate(net) -> dict:
        net.eval()
        out = {}
        for split, (lat_d, cap_d) in eval_sets.items():
            out[split] = {}
            for b, r in enumerate(R):
                ts, eps = eval_noise[split][r]
                bs = bucket_info[r]["micro_batch"]
                tot, cnt = 0.0, 0
                for d in range(cfg.val_draws):
                    for i in range(0, len(lat_d[r]), bs):
                        x0 = lat_d[r][i : i + bs]
                        tok, mask, pooled = cond(cap_d[r][i : i + bs])
                        ridx = torch.full((len(x0),), b, device=dev, dtype=torch.long)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            l = flow_loss(net, x0, ts[d, i : i + bs], eps[d, i : i + bs], tok, mask, pooled, ridx)
                        tot += l.sum().item()
                        cnt += len(l)
                out[split][str(r)] = round(tot / cnt, 6)
        net.train()
        return out

    val_history = []

    def run_eval(step):
        t0 = time.perf_counter()
        rec = {"step": step, "raw": evaluate(model), "ema": evaluate(ema)}
        rec["ema_extra"] = evaluate_extra(ema)
        rec["eval_s"] = round(time.perf_counter() - t0, 2)
        val_history.append(rec)
        print(f"[val] step {step} raw val " + " ".join(f"{k}:{v:.4f}" for k, v in rec["raw"]["val"].items())
              + " | ema val " + " ".join(f"{k}:{v:.4f}" for k, v in rec["ema"]["val"].items()), flush=True)

    metrics["setup_timings_s"] = dict(timer.t)
    metrics["setup_total_s"] = round(time.perf_counter() - t_start, 2)
    dump()

    # ---- training loop
    run_eval(0)
    g_train = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
    nb = len(R)
    hist = np.zeros(nb, dtype=np.int64)
    samples_seen = np.zeros(nb, dtype=np.int64)
    micro_ms = [[] for _ in range(nb)]
    peak_mem = np.zeros(nb)
    loss_curve, bucket_curve = [], {str(r): [] for r in R}
    win_loss, win_gn, win_b = [], [], [[] for _ in range(nb)]
    train_wall, eval_wall = 0.0, 0.0
    stopped_by = "max_steps"
    status = "ok"
    step = 0
    schedule = bucket_schedule(cfg.seed, cfg.max_steps, cfg.grad_accum, cfg.bucket_weights)
    grad_check = None
    model.train()
    torch.cuda.synchronize()
    seg_start = time.perf_counter()

    for step in range(cfg.max_steps):
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step, cfg)
        micro_losses, micro_b, events = [], [], []
        for k in range(cfg.grad_accum):
            b = int(schedule[step, k])
            r = R[b]
            idx = samplers[b].next()
            x0 = train_lat[r][idx]
            ci = train_cap[r][idx]
            drop = torch.rand(len(ci), device=dev, generator=g_train) < cfg.caption_dropout
            ci = torch.where(drop, torch.full_like(ci, cache.null_idx), ci)
            tok, mask, pooled = cond(ci)  # cached lookup — CLIP never runs here
            t = sample_t(len(ci), bucket_info[r]["timestep_shift"], dev, g_train)
            eps = torch.randn(x0.shape, device=dev, generator=g_train)
            ridx = torch.full((len(ci),), b, device=dev, dtype=torch.long)
            torch.cuda.reset_peak_memory_stats()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = flow_loss(fwd, x0, t, eps, tok, mask, pooled, ridx).mean()
            (loss / cfg.grad_accum).backward()
            e1.record()
            peak_mem[b] = max(peak_mem[b], torch.cuda.max_memory_allocated() / 2**30)
            micro_losses.append(loss.detach())
            micro_b.append(b)
            events.append((b, e0, e1))
            hist[b] += 1
            samples_seen[b] += len(ci)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        vals = torch.stack(micro_losses + [gn.float()]).tolist()  # one sync per step
        ml, gnv = vals[:-1], vals[-1]
        if not all(math.isfinite(v) for v in vals):  # checked BEFORE the update touches weights
            status, stopped_by = "aborted_nonfinite", "nonfinite_loss"
            print(f"[abort] non-finite loss/grad at step {step}: {vals}", flush=True)
            break
        if step == cfg.grad_check_step:  # fail closed on any frozen/disconnected parameter
            dead = [n_ for n_, p_ in model.named_parameters()
                    if p_.requires_grad and (p_.grad is None or p_.grad.abs().max().item() == 0.0)]

            def gnorm(mod):
                return math.sqrt(sum(float(q.grad.float().pow(2).sum()) for q in mod.parameters()
                                     if q.grad is not None))

            grad_check = {
                "step": step,
                "trainable_params": sum(1 for p_ in model.parameters() if p_.requires_grad),
                "params_without_grad": dead,
                "txt_in_grad_norm": round(gnorm(model.txt_in), 6),
                "pooled_embed_grad_norm": round(gnorm(model.y_embed), 6),
                "text_stream_grad_norm_per_block": [round(gnorm(blk.txt), 6) for blk in model.blocks],
                "image_stream_grad_norm_per_block": [round(gnorm(blk.img), 6) for blk in model.blocks],
            }
            if dead:
                status, stopped_by = "aborted_frozen_params", "frozen_params"
                print(f"[abort] parameters with no gradient at step {step}: {dead}", flush=True)
                break
        opt.step()
        opt.zero_grad(set_to_none=True)
        decay = min(cfg.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
        for b, e0, e1 in events:
            micro_ms[b].append(e0.elapsed_time(e1))
        win_loss.append(float(np.mean(ml)))
        win_gn.append(gnv)
        for b, l in zip(micro_b, ml):
            win_b[b].append(l)

        if (step + 1) % cfg.log_every == 0:
            loss_curve.append({"step": step + 1, "loss": round(float(np.mean(win_loss)), 5),
                               "grad_norm": round(float(np.mean(win_gn)), 4), "lr": lr_at(step, cfg)})
            for b, r in enumerate(R):
                if win_b[b]:
                    bucket_curve[str(r)].append({"step": step + 1, "loss": round(float(np.mean(win_b[b])), 5)})
            win_loss, win_gn, win_b = [], [], [[] for _ in range(nb)]

        now = time.perf_counter()  # loss .tolist() above already synced this step
        if (step + 1) % cfg.val_every == 0:
            train_wall += now - seg_start
            run_eval(step + 1)
            eval_wall += val_history[-1]["eval_s"]
            print(f"[train] step {step+1} loss {loss_curve[-1]['loss']:.4f} "
                  f"steps/s {(step+1)/train_wall:.2f}", flush=True)
            torch.cuda.synchronize()
            seg_start = time.perf_counter()
        elif train_wall + (now - seg_start) > cfg.train_time_budget_s:
            stopped_by = "time_budget"
            break
        elif now - t_start > cfg.total_time_budget_s - 60.0:
            stopped_by = "total_time_budget"
            break
    else:
        step = cfg.max_steps - 1

    torch.cuda.synchronize()
    train_wall += time.perf_counter() - seg_start
    steps_done = step + 1 if status == "ok" else step
    if status == "ok" and (not val_history or val_history[-1]["step"] != steps_done):
        run_eval(steps_done)
        eval_wall += val_history[-1]["eval_s"]

    clip_calls_in_loop = tc.ENCODER_FORWARD_CALLS - clip_calls_before_loop

    # ---- sampler sanity check (EMA, CFG): finite + latent scale vs. data
    sampler_check = {}
    if status == "ok":
        g = torch.Generator(device=dev).manual_seed(cfg.seed + 7)
        for b, r in enumerate(R):
            ci = val_cap[r][:2]
            tok, mask, pooled = cond(ci)
            ridx = torch.full((2,), b, device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = euler_sample(ema, (2, *val_lat[r].shape[1:]), bucket_info[r]["timestep_shift"],
                                 tok, mask, pooled, ridx, null, cfg_scale=4.0, steps=28, generator=g)
                img = vae.decode(z / sf).sample.float().clamp(-1, 1)
            sampler_check[str(r)] = {"finite": bool(torch.isfinite(z).all()), "latent_std": round(z.std().item(), 4),
                                     "data_latent_std": bucket_info[r]["latent_std"],
                                     "pixel_std": round(img.std().item(), 4)}

    # ---- checkpoint (gitignored; not synced back by run_gpu.py)
    if status == "ok":
        ckpt_dir = HERE / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        torch.save({"step": steps_done, "model": model.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "samplers": [s.state() for s in samplers], "config": asdict(cfg)},
                   ckpt_dir / f"{cfg.name}_final.pt")

    # ---- metrics
    total_micro = hist.sum()
    expected = total_micro * np.asarray(cfg.bucket_weights)
    chi2 = float(((hist - expected) ** 2 / np.maximum(expected, 1e-9)).sum())
    for b, r in enumerate(R):
        bi = bucket_info[r]
        bi["microsteps"] = int(hist[b])
        bi["samples_seen"] = int(samples_seen[b])
        bi["epochs_seen_incl_flips"] = round(samplers[b].epochs_seen(int(samples_seen[b])), 2)
        bi["peak_mem_gb"] = round(float(peak_mem[b]), 2)
        ms = micro_ms[b][5:] or micro_ms[b]
        bi["ms_per_microstep_median"] = round(float(np.median(ms)), 2) if ms else None
        bi["fwd_bwd_samples_per_s"] = round(bi["micro_batch"] / (bi["ms_per_microstep_median"] / 1e3), 1) if ms else None
        bi["approx_tflops_achieved"] = (
            round(bi["approx_flops_per_microstep"] / (bi["ms_per_microstep_median"] / 1e3) / 1e12, 1) if ms else None)
        if bi["epochs_seen_incl_flips"] > cfg.epochs_warn:
            bi["warning"] = f"pool repeated {bi['epochs_seen_incl_flips']}x (> {cfg.epochs_warn}); overfitting risk"

    final = val_history[-1] if val_history else None
    tokens = sum(int(hist[b]) * bucket_info[r]["tokens_per_microbatch"] for b, r in enumerate(R))
    metrics.update({
        "status": status,
        "stopped_by": stopped_by,
        "bucket_histogram": {str(r): int(hist[b]) for b, r in enumerate(R)},
        "bucket_chi2": {"stat": round(chi2, 3), "df": nb - 1, "crit_0.05": 7.815, "balanced": chi2 < 7.815},
        "text_cache": {
            "meta": cache.meta,
            "clip_forward_calls_building_cache": clip_calls_before_loop,
            "clip_forward_calls_during_training": clip_calls_in_loop,
            "clip_resident_during_training": False,
        },
        "train": {
            "optimizer_steps": steps_done,
            "micro_steps": int(total_micro),
            "grad_accum": cfg.grad_accum,
            "train_wall_s": round(train_wall, 2),
            "eval_wall_s": round(eval_wall, 2),
            "steps_per_sec": round(steps_done / train_wall, 3),
            "samples_per_sec": round(float(samples_seen.sum()) / train_wall, 1),
            "seq_tokens_per_sec": round(tokens / train_wall, 0),
            "loss_curve": loss_curve,
            "per_bucket_loss_curve": bucket_curve,
        },
        "val": {
            "protocol": f"held-out {len(val_ids)} images; per-res MSE(v) with fixed seeded (t, eps), "
                        f"{cfg.val_draws} draws/image from that resolution's shifted logit-normal; conditional "
                        "(no caption dropout). train_subset = first 64 train images, same protocol.",
            "final_step": final["step"] if final else None,
            "final_val_loss_raw": final["raw"]["val"] if final else None,
            "final_val_loss_ema": final["ema"]["val"] if final else None,
            "initial_val_loss": val_history[0]["raw"]["val"] if val_history else None,
            "best_val_loss_raw": ({r_: min(((h["raw"]["val"][r_], h["step"]) for h in val_history))
                                   for r_ in map(str, R)} if val_history else None),
            "final_val_uniform_t_ema": final["ema_extra"]["val_uniform_t"] if final else None,
            "final_text_conditioning_gap_ema": final["ema_extra"]["text_conditioning_gap"] if final else None,
            "uniform_t_protocol": f"EMA, val split, shared t grid (j+0.5)/{cfg.val_t_grid}, fixed eps; removes the "
                                  "per-res timestep-shift confound. gap = uncond - cond loss (>0 => text is used).",
            "history": val_history,
        },
        "sampler_check": sampler_check,
        "grad_flow_check": grad_check,
        "compile": {"enabled": cfg.compile, "graphs_after_warmup": graphs_after_warmup,
                    "graphs_compiled_during_training": dynamo_counters["stats"]["unique_graphs"] - graphs_after_warmup},
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    })
    dump()
    print(f"[done] status={status} stopped_by={stopped_by} steps={steps_done} "
          f"steps/s={metrics['train']['steps_per_sec']} hist={metrics['bucket_histogram']} "
          f"clip_calls_in_loop={clip_calls_in_loop} total={metrics['total_wall_s']}s", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
