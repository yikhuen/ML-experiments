# dit-flow-01 — Multi-Resolution Rectified-Flow DiT (design)

Status: implemented (`train.py`, `model.py`, `flow.py`, `cache_text.py`). Scope: a small text-to-image model trained in pixel space on
`data_loader.py` captioned art (≤512 images), conditioned on `openai/clip-vit-base-patch32`, at 64/128/256/512px
on one H100.

## 0. Requirements and how they are met

| # | Requirement | How it is met | Section |
|---|---|---|---|
| R1 | Balanced multi-res bucketing over 64/128/256/512, high-res not starved | Each optimizer step = 4 micro-steps, **one per resolution**. Each resolution gets exactly 1/4 of the gradient weight in every update, with resolution-aware timestep shift. | §3 |
| R2 | Unfrozen text conditioning that evolves across **every** DiT block | MM-DiT dual-stream blocks: text tokens have their own trainable weights in every block and are **rewritten by every block** (joint attention + text MLP). Block *l+1* sees block *l*'s text output, not the raw CLIP tokens. | §4.2 |
| R3 | CLIP text embeddings cached once before training; grad accum never recomputes them | `cache_text.py` runs CLIP once, writes `cache/clip_text.pt`. `train.py` never instantiates CLIP; micro-steps index a GPU-resident tensor. | §2 |

**R2 vs R3 — how they fit together.** Caching only works if the CLIP *encoder* itself is frozen, so it is. What
R2 asks to keep unfrozen is the *text conditioning inside the DiT*: the input projection and the per-block text
stream. All of that is trainable and runs again in every forward pass, as it must for gradients to reach it. That
is the DiT's own text stream running, not CLIP running again. Fine-tuning CLIP itself is out of scope
(see §9) because it would make caching impossible.

## 1. Data

- Source: `load_captioned_images` returns PIL images, captions, and `ds_name`. Log `ds_name` in `metrics.json`.
  Load the whole dataset (833 images) and **keep only images whose native short side is ≥ 512**, up to 512 of
  them. No bucket then trains on upsampled targets. (The first run took the first 512 images unfiltered, and 34%
  of its 512px targets were bicubic upsamples from as small as 431px.)
- Split: deterministic (seed 0) 32 held-out images for validation, the rest for training.
- Pixel cache: before training, resize every image to all 4 resolutions with `resize_to_tensor` and store them as
  **uint8** on the GPU (≈1.04 MB/image across all 4 resolutions, so about 0.5 GB for 512 images). The training
  loop never calls PIL and needs no DataLoader workers. Dequantize to `[-1, 1]` bf16 on the fly.
- Augmentation: random horizontal flip only.
- Known limitations (leaving `data_loader.py` unchanged):
  - `resize_to_tensor` squashes to a square, which distorts non-square images. The candidate datasets are mostly
    square, so this is acceptable here.
  - Upsampling is prevented by the native-size filter above. `metrics.json → data.upsampled_fraction` records
    the fraction per resolution, and it should be 0 everywhere. Blurry upsamples are easy to denoise, so they
    pushed the 512 loss down without the model learning any real detail.

## 2. Text embedding cache (R3)

`cache_text.py`, run once and idempotent:

1. Load `CLIPTokenizer` + `CLIPTextModelWithProjection` (`openai/clip-vit-base-patch32`), `eval()`, `torch.no_grad()`.
2. Tokenize with `padding="max_length", max_length=77, truncation=True`.
3. Store, in fp16:
   - `tokens`: `last_hidden_state`, shape `[N, 77, 512]` (already passed through CLIP's final LayerNorm in HF),
   - `pooled`: `text_embeds` (projected pooled EOS), shape `[N, 512]`,
   - `mask`: `attention_mask`, shape `[N, 77]` (bool),
   - `null_tokens` / `null_pooled` / `null_mask`: the empty caption `""`, used for CFG dropout,
   - metadata: model id + revision, `ds_name`, `sha256` over the caption list, tokenizer settings.
4. Size is ~40 MB for N=512, so it lives entirely on the GPU during training.

`train.py` contract:
- Loads `cache/clip_text.pt` and checks its metadata hash against the current captions. If the hash doesn't
  match, it stops with an error and never re-encodes silently.
- **Never imports or constructs a CLIP model.** The sample's dataset index selects its text, e.g.
  `tokens[idx]`. CFG dropout (p=0.1) uses `torch.where` against the cached null embedding. It doesn't
  re-tokenize `""`.
- Cached tensors are constants (`requires_grad=False`). Grad flows into the trainable projection *after* them.
- Guard test: patch `CLIPTextModel.forward` to raise, then run 1 optimizer step (4 micro-steps). It must pass.

## 3. Multi-resolution bucketing (R1)

### 3.1 Schedule: one resolution per micro-step

```
optimizer step k:
  micro-step 0: 512px batch   (largest first, so an OOM shows up on step 0)
  micro-step 1: 256px batch
  micro-step 2: 128px batch
  micro-step 3:  64px batch
  -> clip grad, AdamW step, EMA update, zero grad
```

- Four resolutions and four grad-accum micro-steps: each update includes **every resolution exactly once**.
  Resolutions get equal step counts automatically, and the next update can't drift toward low-res.
- Each resolution has an **independent** shuffled sampler over the train split. All images exist at all
  resolutions, so no bucket can run dry. Seeds per (resolution, epoch) are kept separate so the same images
  don't appear at all 4 resolutions in the same step.
- Ways this design avoids starving high-res:
  - *Sampling buckets in proportion to image count or by uniform random draw.* Either one gives noisy coverage
    within each update. The fixed rotation removes that noise.
  - *Summing loss over pixels.* Low-res would dominate per image, while 512 would dominate per batch. Instead each
    micro-step's loss is the **mean over its own elements**, divided by 4. Every resolution contributes the same
    gradient weight no matter how many pixels or images it has.
  - *Using the same noise schedule at every resolution.* At high resolution, a given t destroys less signal
    (neighbouring pixels are redundant), so 512 would see mostly "easy" timesteps. Fixed by the shift in §3.3.

### 3.2 Per-resolution batch size (micro-batch)

Patch size is 8 at every resolution, so the number of image tokens varies with resolution:

| res | grid | img tokens | micro-batch (default) | tokens / micro-step |
|---|---|---|---|---|
| 64  | 8×8   | 64   | 64 | 4 096 |
| 128 | 16×16 | 256  | 32 | 8 192 |
| 256 | 32×32 | 1024 | 16 | 16 384 |
| 512 | 64×64 | 4096 | 8  | 32 768 |

(Each sample also carries 77 text tokens.) 512 still gets fewer images per step. That is deliberate: its gradient
is averaged over 32k tokens, and its loss weight is equal to the others. If per-resolution validation loss
(§7) shows 512 lagging, the knobs to turn are, in order: (a) raise the 512 micro-batch, using activation
checkpointing if needed; (b) set the loss weights to w = {64: 0.8, 128: 0.9, 256: 1.1, 512: 1.2}, normalized to
sum to 4. Lowering any other resolution's weight to zero is not an option.

### 3.3 Resolution-dependent timestep shift

Rectified-flow time is t ∈ [0, 1], with t=1 being pure noise. Sample t₀ ~ logit-normal(0, 1), then shift it:

```
t = s·t₀ / (1 + (s − 1)·t₀),     s_r = max(1, r / 128)  ->  s = {1, 1, 2, 4}
```

Use the same `s_r` at sampling time. The value of s_r is a tunable hyperparameter. Ablation: s_r = r/64 (that is,
1, 2, 4, 8).

**Stratified t₀.** Each micro-batch of size B draws one t₀ from each of B equal-probability strata of the
logit-normal: u_i = (i + U_i)/B, z = √2·erfinv(2u − 1). With only 8 samples per step at 512px, iid draws often
cluster in one part of the noise range. Stratifying covers the full range every step and lowers that bucket's
gradient variance without changing the loss's expectation.

## 4. Model

### 4.1 Shape (default, ~110M params)

| | |
|---|---|
| Input | pixels `[B, 3, r, r]` → patchify p=8 → linear 192→D |
| Width D / depth / heads | 512 / 12 / 8 (head dim 64) |
| Block | MM-DiT dual-stream (§4.2) |
| Norm | adaLN-Zero (gates zero-init) + RMSNorm QK-norm (keeps attention logits stable as token count changes 64→4096) |
| MLP | GELU(tanh), ratio 4 |
| Image positions | 2D axial RoPE on image tokens. Coordinates are **normalized to a fixed 64-unit span**: `pos = (i + 0.5)·64/G`. The same spot in the image gets the same phase at every resolution. |
| Text positions | none added (CLIP tokens already encode position) |
| Global cond `c` | `MLP(timestep_sincos(t)) + MLP(pooled_clip) + Embedding(res_id)` → SiLU → per-block adaLN |
| Output | final adaLN → linear D→192 (zero-init) → unpatchify → v̂ `[B, 3, r, r]` |
| Smoke config | D=256, depth 4, heads 4 (~7M) |

### 4.2 Text conditioning that evolves per block (R2)

```
h_txt⁰ = Linear(512 → D)(clip_tokens)           # trainable
h_img⁰ = PatchEmbed(x_t)

for l in 0..L-1:                                # every block has its own text weights
    a_img, a_txt = adaLN_l^img(c), adaLN_l^txt(c)
    q,k,v = concat( QKV_l^txt(norm(h_txt)·a_txt),  QKV_l^img(norm(h_img)·a_img) )   # QK-norm on q,k
    o_txt, o_img = split( SDPA(q, k, v, key_padding_mask=[text_mask ; ones]) )
    h_txt += gate·Proj_l^txt(o_txt);  h_txt += gate·MLP_l^txt(norm(h_txt))     # text gets rewritten
    h_img += gate·Proj_l^img(o_img);  h_img += gate·MLP_l^img(norm(h_img))
```

- **Not frozen across layers:** in a standard cross-attention DiT, every block attends to the same fixed text
  tokens. Here, block *l* reads `h_txt^l`, which was produced by blocks 0..l−1 after attending to the noisy image
  at the current t. The text representation therefore changes with depth, with t (through adaLN), and with the
  image content.
- Each block has its own text-stream parameters (adaLN, QKV, Proj, MLP). They are **not shared** across blocks,
  and none are frozen.
- Last block: the text output is never read, so its text stream is **K/V-only**: no Q, Proj or MLP (a stricter
  form of SD3's `context_pre_only`, which leaves no unused parameters). Text still supplies K/V in that block.
- Pad tokens are masked out as keys. The null caption keeps BOS/EOS, so CFG-dropped samples still have valid keys.
  Because masked keys contribute nothing, the cache is trimmed to the longest caption, rounded up to a multiple
  of 8. Image outputs are identical to using all 77 tokens.
- Tests (`tests/test_design_contracts.py`):
  Zero init means gradients open up one stage per optimizer step. Step 1 gives the final layer a gradient,
  step 2 opens the image gates, and step 3 opens the text gates (text affects the loss only through image
  attention). Tests 1 and 2 therefore run **after three optimizer steps**, not at init.
  1. `h_txt^l` differs from `h_txt^{l+1}` for every l < L−1 (it is not a pass-through).
  2. After the next backward pass, every text-stream param (all blocks, plus `txt_embed`) has nonzero `.grad`.
  3. No parameter of the text stream has `requires_grad=False`.

## 5. Rectified-flow objective

```
x₀ ~ data, ε ~ N(0, I), t ~ shifted logit-normal (§3.3)
x_t = (1 − t)·x₀ + t·ε
target v = ε − x₀
L_r = mean( (v̂_θ(x_t, t, text, r) − v)² )         # mean over its own B·3·r·r elements
loss_step = Σ_r  w_r · L_r / 4                       # w_r = 1 by default
```

Pixel patches are 192-dimensional and D=512, so plain v-prediction should be fine. If high-res samples come out
noisy or washed out, a fallback is to have the network predict x̂₀ and convert it to v̂ = (x_t − x̂₀)/t (t clamped
≥ 0.05), keeping the same v-loss.

## 6. Training loop

- AdamW(lr 1e-4, β=(0.9, 0.95), wd 0), 1k-step linear warmup, then constant. Grad clip 1.0. bf16 autocast with
  fp32 master weights.
- Throughput (measured with `bench_step.py` on the 1-CPU H100 worker; eager → graphed/compiled):
  - **Each MM-DiT block gets its own `torch.compile` with `dynamic=False`** (regional compile, ~60–70s total
    for both block variants × 4 shapes). The 512px micro-step was bound by small unfused elementwise ops (RoPE,
    RMSNorm, modulate, gates) at width 512. Compile cuts it 157 → ~80 ms.
  - **One CUDA graph per resolution micro-step.** At 64/128px the eager loop was ~65% CPU launch overhead
    (61 ms eager vs 22 ms graphed at 64px). Each micro-step splits into random draws, written in place into
    static per-resolution buffers outside the graph, and a deterministic gather→forward→loss→backward inside
    the graph. Gradients accumulate into preallocated `.grad` tensors across the 4 replays. Clip, AdamW and
    EMA run outside the graphs.
  - The batch sampler lives on the GPU, so the loop has no host→device copies or syncs.
  - Safety: tests check graph-vs-eager gradient equality, and at step 100 the run compares graph+compile
    gradients against uncompiled eager ones on identical inputs. It aborts if their cosine is < 0.999.
  - Kept on purpose: the text key-padding mask costs ~1.7 ms per layer of attention at 512px (cuDNN masked
    4.15 ms vs unmasked 2.50 ms fwd+bwd, roughly 10% of a step). Dropping it would change what the model
    attends to (SD3-style unmasked pads), so it stays a modeling ablation, not a speed fix.
- EMA of weights, decay 0.999; sampling uses the EMA weights.
- The loss of each micro-step is divided by 4 before `backward()`. `optimizer.step()` runs only after micro-step 3.
- Budget: 20k optimizer steps (=80k micro-steps) is the target. In practice the worker caps each job at 900s,
  so `train.py` stops on a 540s training-loop budget (`time_budget_s`), and warmup is 200 steps. There are no
  checkpoints: the remote job directory is ephemeral and `.pt` files aren't synced back.
- Launch: `python scripts/run_gpu.py --gpu h100 --cmd "python experiments/dit-flow-01/train.py"`, run from the
  repo root. The first run is the smoke config at 200 steps.

## 7. Sampling and evaluation

- Sampler: Euler ODE, 50 steps from t=1 to t=0 on the shifted grid for resolution r. CFG scale 4.0, applied as
  `v_u + g·(v_c − v_u)`, with `v_u` taken from the cached null embedding.
- Every 2k steps: 8 fixed prompts × fixed seeds × 4 resolutions, saved to `samples/step_{k}_{r}.png`.
- **Per-resolution held-out loss** at fixed t ∈ {0.1, 0.3, 0.5, 0.7, 0.9} with fixed noise seeds. This is the
  primary check for whether high-res is being starved: all 4 curves should keep going down, and 512 shouldn't
  plateau while 64 is still improving.
  - Don't compare the fixed-t numbers *across* resolutions. At the same t, a 512px image keeps far more signal
    (neighbouring pixels are redundant), so 512 always looks "best".
  - The fairer cross-resolution view is `shifted`: the same grid passed through each resolution's training
    shift, t_r = shift(t, s_r), i.e. the same quantile of the noise distribution that resolution trains on.
- **Text-conditioning check:** `null_shifted` repeats `shifted` with the cached null caption, and
  `text_gain = null − cond`. If it stays > 0, the model is using the text. `text_stream_update_ratio` records
  ‖Δh_txt‖/‖h_txt‖ for every block l < L−1. If every entry is > 0, the text is being rewritten in every block
  (not frozen across layers).
- `metrics.json`: `ds_name`, config, per-resolution train loss EMA, per-resolution held-out loss per t, and
  throughput (img/s and tokens/s per resolution), all written at each eval.
- Optional: CLIP-score using the image tower of the same CLIP checkpoint. Treat it as a coarse signal only,
  because the model was conditioned on that CLIP's text tower.

## 8. Files

```
experiments/dit-flow-01/
  DESIGN.md          this doc
  data_loader.py     existing, unchanged
  config.py          dataclass configs: default + smoke
  cache_text.py      §2, one-time CLIP pass -> cache/clip_text.pt
  model.py           MM-DiT, RoPE, adaLN-Zero (§4)
  flow.py            t sampling + shift, loss, Euler/CFG sampler (§3.3, §5, §7)
  train.py           pixel cache, 4-micro-step multi-res loop, eval, metrics.json (§3, §6)
  bench_step.py      eager vs CUDA-graph vs compiled micro-step timing, SDPA mask cost
  tests/             text-stream, no-CLIP-in-loop, micro-step balance, graph-vs-eager tests
```

## 9. Out of scope / open questions

- **Fine-tuning CLIP.** Incompatible with R3: cached embeddings would go stale after the first update. If we ever
  want it, the only approach consistent with R3 is to keep caching and *add* a trainable text refiner, which the
  per-block stream (§4.2) already is.
- **Latent-space training (VAE).** Skipped. At 64px an f=8 VAE leaves only an 8×8 latent. Pixel space keeps all
  four resolutions meaningful.
- **Aspect-ratio buckets.** Not needed while the loader outputs squares.
- **Overfitting.** With ≤480 train images, memorization is expected. The held-out loss shows when it starts, but
  that's fine for a learning prototype.
