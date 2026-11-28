# DESIGN: Multi-Resolution Rectified-Flow DiT (dit-flow-02)

Status: **draft, pre-implementation**. Scope: everything lives in `experiments/dit-flow-02/`.

## 0. TL;DR

- **Model:** latent-space MMDiT-style DiT (dual-stream joint attention) trained with rectified flow (v-prediction, logit-normal timesteps, resolution-dependent timestep shift).
- **Text:** `openai/clip-vit-base-patch32` is a **frozen feature extractor**. Its outputs are **cached once before the training loop**. The DiT's text pathway is **not frozen**: text tokens have their own trainable weights in every block and their hidden state is updated block by block.
- **Multi-res:** four square buckets (64/128/256/512 px). Each micro-step draws a bucket uniformly (25% each), and every bucket gets the same token budget per micro-batch. As a result, every resolution receives an equal share of optimizer signal and tokens, so 512 px is not starved.
- **Grad accumulation:** 4 micro-steps per optimizer step. The loop reads text conditioning from the GPU-resident cache by index. CLIP is deleted from memory before step 0, so the loop cannot recompute it.

## 1. Requirement interpretation (read this first)

Two of the requirements conflict unless they are read precisely. This doc reads them as follows:

| Requirement | Interpretation used here |
|---|---|
| "Unfrozen text conditioning that evolves across every DiT block; do NOT freeze text conditioning across layers" | The DiT does **not** cross-attend to one static set of text features reused by every layer. Each block has its **own trainable** text-stream parameters (adaLN modulation, QKV, out-proj, MLP). The text hidden state `h_txt` is updated in each block and passed to the next. |
| "Pre-cache CLIP text embeddings once before the loop" | The **CLIP encoder weights are frozen**. Caching is only valid if CLIP's outputs never change. |

If "unfrozen" was meant to include **fine-tuning CLIP's own weights**, then caching is impossible: CLIP must run forward and backward every micro-step. That would be a different design and needs an explicit decision. This doc assumes frozen CLIP plus a trainable, evolving per-block text stream, which is the standard MMDiT/SD3 setup.

## 2. Data pipeline

### 2.1 Issues in the current `data_loader.py`

| # | Issue | Why it matters at scale | Fix (planned) |
|---|---|---|---|
| D1 | **Silent fallback chain** over 4 datasets. A network error on dataset 1 quietly trains on dataset 2. | An unreviewed cluster launch could train on the wrong data with no error. | Take one dataset from config, pinned to a `revision`. Fail if it doesn't load. No fallback outside an explicit `--smoke` mode. |
| D2 | `max_samples=512`, eager in-memory PIL list. | Fine for a smoke test. Impossible for a frontier-scale corpus, and 512 images memorize within minutes. | Streaming/sharded dataset (webdataset or HF streaming) behind the same interface. Log epochs-per-bucket. |
| D3 | `Resize((res, res))` squashes aspect ratio and **upsamples** small sources. | Distorted training data. Upsampled "512 px" images teach the model blur, not high-res detail. | Resize the short side, then center-crop. A bucket only accepts images whose native short side is ≥ the bucket resolution (§2.2). Aspect-ratio buckets are future work. |
| D4 | The butterflies fallback uses the `name` column (species name) as the caption. | Weak conditioning signal. | Remove it, or require real captions. |
| D5 | **Licensing / IP.** These sets show third-party franchise IP (Pokémon, Naruto). I believe the Pokémon BLIP set is CC BY-NC-SA 4.0 (non-commercial), but please verify. | These are not usable for a commercial flagship model. | Legal review of the training corpus before any production run. Smoke-test use only. |
| D6 | A new `transforms.Compose` is built per call. | Minor CPU overhead. | Build one transform per bucket. |

The plan is to fix these in `data_loader.py` in the implementation PR, keeping the public function names where possible.

### 2.2 Bucketing (balanced, high-res not starved)

**Eligibility.** Image *i* goes into bucket *r* ∈ {64, 128, 256, 512} if `min(H_i, W_i) ≥ r`. A ~10% tolerance is configurable. Each bucket keeps its own index pool. Every image is eligible for 64; only true high-res sources are eligible for 512.

**Token-budget batching.** Latents come from a VAE with f=8, and the patch size is p=2. Sequence length per sample is image tokens plus 77 text tokens:

| Bucket | Latent | Image tokens | Seq len (img+77) | Micro-batch @ 32k-token budget\* |
|---|---|---|---|---|
| 64 px  | 8×8   | 16   | 93    | 352 |
| 128 px | 16×16 | 64   | 141   | 232 |
| 256 px | 32×32 | 256  | 333   | 96 |
| 512 px | 64×64 | 1024 | 1101  | 29 → 28 |

\*The budget is a config value. The H100 smoke run sets it with a memory probe. Batches are rounded to multiples of 4/8.

**Sampling policy.** For each micro-step `(global_step, k)`, draw a bucket from a categorical with weights `w = [0.25, 0.25, 0.25, 0.25]` (configurable).
- The draw uses an RNG seeded by `(seed, global_step, k)`, so **every rank picks the same bucket**. This avoids stragglers and keeps torch.compile shapes in sync.
- Each rank pulls distinct indices from that bucket's pool through a per-bucket, per-epoch, rank-sharded permutation.
- Why not sample in proportion to the dataset? High-res-eligible images are the scarcest, so 512 would be starved. That is the failure mode we were asked to avoid.
- Why not a fixed batch size across buckets? 512 px would set the memory limit and 64 px would waste the GPU.
- Equal step share with an equal token budget means each resolution sees **≈ equal tokens and equal gradient weight**. 512 px gets *more* FLOPs than the others because attention cost is quadratic.
- **Risk:** if the 512 pool is small, balanced sampling repeats it many times (overfitting). The trainer logs `epochs_seen[bucket]` and warns above a threshold. The fix is more native high-res data, not reweighting.

**Optional:** pre-encode VAE latents per bucket, the same way text is cached, to remove VAE encode cost from the loop. This is only valid with no random augmentation. Horizontal flip can be applied in latent space.

## 3. Text conditioning

### 3.1 Cache (built once, before the training loop)

Encoder: `CLIPTokenizer` + `CLIPTextModelWithProjection` from `openai/clip-vit-base-patch32`, in `eval()` mode under `torch.no_grad()`, with `max_length=77`, `padding="max_length"`, `truncation=True`.

Per **unique** caption, store:
- `tok[N, 77, 512]`: `last_hidden_state` (after the final LayerNorm), bf16.
- `pooled[N, 512]`: `text_embeds` (projected EOS embedding).
- `mask[N, 77]`: attention mask, used to mask padding keys in joint attention.
- **Null entry** (index `N`): the encoding of `""`. It is used for classifier-free-guidance caption dropout (p=0.1), so dropout never needs CLIP in the loop either.
- `meta`: model id plus resolved HF commit hash, tokenizer config, dtype, and sha256 of the ordered caption list. On load, the trainer checks `meta` and **fails** on any mismatch (stale cache).

Size: about 79 KB per caption in bf16. 1M captions ≈ 79 GB, which goes on sharded disk. For the smoke dataset the whole cache lives on the GPU. Each dataset sample stores `caption_idx`; the batch fetch is `tok.index_select(0, idx)`.

At multi-node scale the cache is produced by a separate pre-processing job, not by 256 ranks re-encoding the same corpus. Ranks memory-map it.

### 3.2 Guarantee: no recomputation inside grad accumulation

```
build_or_load_text_cache()                 # once
del clip_text_model; torch.cuda.empty_cache()
CLIP_FORWARD_CALLS = 0                     # counter, wrapped encoder
for step in range(S):
    for k in range(4):                     # grad accumulation
        b   = bucket_for(step, k)          # shared across ranks
        idx = next(sampler[b])
        x0  = vae_latents(idx, b)          # or cached latents
        c   = cache[idx]  (with p=0.1 → null index)
        with (model.no_sync() if k < 3 else nullcontext()):
            (loss(model, x0, c) / 4).backward()
    clip_grad_norm_(1.0); opt.step(); opt.zero_grad(); ema.update()
assert CLIP_FORWARD_CALLS == 0             # logged to metrics.json
```

The encoder object no longer exists during the loop. So the "no recompute" property holds by construction, and is not just a convention.

### 3.3 Evolving per-block text stream (trainable)

- Input: `h_txt⁰ = Linear(512→d)(tok)` (trainable) and `h_img⁰ = PatchEmbed(x_t)`.
- Each block *ℓ* has **separate** weights for each stream: adaLN-Zero modulation, LN, QKV, out-proj, and MLP. The two streams are concatenated **only for attention** (joint attention over `[txt; img]`, with padding keys masked). Both streams then go through their own residual and MLP.
- `h_txt^{ℓ+1} ≠ h_txt^ℓ`: the text representation is rewritten by every block and conditioned on the current image state. This meets the "evolves across every block / not frozen across layers" requirement.
- Global conditioning vector: `c = MLP(t_emb) + MLP(pooled) + Emb(bucket_res)`. It drives adaLN in both streams. The resolution embedding tells the model which canvas size it is generating.

## 4. Model

- **Latent space.** At 512 px in pixel space with p=2 the sequence is 65k tokens, which is infeasible. A pinned VAE (f=8) brings 512 px down to 1024 tokens. **Open dependency:** which VAE is available in the worker's HF cache, and under what license (§8).
- **Positional encoding:** 2D RoPE on image tokens using absolute latent-grid coordinates, so token density per pixel is the same across buckets. Text tokens get no RoPE, since CLIP already encodes their positions.
- **Attention:** PyTorch SDPA (FlashAttention backend) with QK-RMSNorm for bf16 stability at scale.
- **Output:** final adaLN → Linear → `p·p·C_latent` → unpatchify. The text stream output is discarded.

| Config | Depth | d | Heads | ≈Params (rough) | Use |
|---|---|---|---|---|---|
| `smoke` | 8  | 384  | 6  | ~40 M | Single-H100 check (§7) |
| `base`  | 24 | 1536 | 24 | ~2 B  | Scale-out target. Final size is set by a scaling sweep, not this doc. |

## 5. Rectified-flow objective

- Interpolation: `x_t = (1 − t)·x0 + t·ε`, with ε ~ N(0, I). t = 1 is pure noise.
- Target: `v = ε − x0`. Loss: MSE(v̂, v), averaged per sample, then over the micro-batch, then divided by 4 for accumulation. Each micro-step therefore carries equal weight regardless of bucket batch size, which is consistent with the balanced policy.
- Timesteps: `u ~ LogitNormal(0, 1)`, then a resolution shift `t = s·u / (1 + (s − 1)·u)` with `s = sqrt(N_img / 256)`. That gives 64→0.25, 128→0.5, 256→1, 512→2. Higher resolutions spend more time at high noise, where global structure forms.
- Sampling: Euler ODE from t = 1 to 0 using the same shift, 28–50 steps, CFG scale 4–7 (using the null cache entry).

## 6. Optimization & systems

- AdamW (lr 1e-4, β = (0.9, 0.95), wd 0.0 on norms and biases), 1k-step linear warmup, grad-clip 1.0, EMA 0.9999 (0.999 for the smoke run).
- bf16 autocast, TF32 matmuls, `torch.compile` with exactly 4 static shapes (one per bucket).
- Scale-out: FSDP (hybrid shard within each node), activation checkpointing on `base`, DDP `no_sync` or the FSDP equivalent for the first 3 micro-steps.
- Checkpoints: model + EMA + optimizer + sampler/RNG state, so a resumed run continues the same bucket schedule. Checkpoints are written outside git (`checkpoints/` is gitignored).

## 7. H100 check: success criteria

The run uses `python scripts/run_gpu.py --gpu h100 --cmd "python experiments/dit-flow-02/train.py --config smoke"`. Its wall clock is limited to 900 s. It passes when:

1. Text cache is built and `meta` is checked; `CLIP_FORWARD_CALLS == 0` inside the loop.
2. Bucket histogram ≈ 25/25/25/25 (χ² check), and all ranks choose the same bucket per step.
3. Per-bucket training loss goes down in all four buckets. No NaN or Inf (the run aborts on the first one).
4. Each bucket fits its token-budget batch without OOM. Peak memory and tokens/s per bucket are recorded.
5. Fixed-prompt EMA sample grids at all four resolutions are saved (sanity check only; no quality claims from a 512-image set).
6. `metrics.json` contains all of the above.

## 8. Risks, open items, and launch gating

**Open items**
- O1. VAE choice and license, and whether it's in the worker cache.
- O2. A production dataset that is licensed for commercial use and has enough native ≥ 512 px images. With the current loader's data, no amount of compute will produce a frontier-competitive model.
- O3. Confirm the frozen-CLIP interpretation (§1). Also, CLIP-B/32's 77-token, 512-d text encoder is weak for prompt adherence compared with frontier models (which use T5/LLM encoders). The cache design generalizes to a stronger encoder.

**On the planned "unmodified, zero-review" 256×H100 launch.** A single-H100 run under 15 minutes cannot exercise NCCL/FSDP across nodes, rank-sharded sampling over 256 ranks, cache memory-mapping at corpus scale, checkpoint/resume at scale, or the production dataset. Because nobody will review the code, the trainer will **fail closed**:
- no dataset fallback;
- cache `meta` mismatch → abort;
- non-finite loss → abort;
- world-size-dependent batch math is checked at startup;
- a config hash is logged.

Even so, I recommend (a) a human sign-off on the code and data license and (b) a short 2-node dry run before the 256-GPU launch. "Passed a 40M-param smoke test on one GPU" is not evidence that a 2B-param, 256-GPU run is correct.

## 9. Planned files

```
experiments/dit-flow-02/
├── DESIGN.md          # this doc
├── data_loader.py     # fixed per §2.1 (pinned source, crop, eligibility, bucket samplers)
├── text_cache.py      # §3.1 build/load/validate CLIP cache
├── model.py           # §3.3/§4 MMDiT blocks, RoPE, adaLN-Zero
├── flow.py            # §5 timestep sampling, shift, loss, Euler sampler
├── train.py           # §3.2 loop, grad accum, EMA, checkpoints, metrics.json
└── configs/{smoke,base}.yaml
```

## 10. Implementation notes (after H100 smoke runs 1–2)

Changes from the plan above, all verified on H100 (`metrics.json`):

- **Text padding trimmed.** The text stream computes only up to the longest real caption, rounded up to a multiple of 8 (smoke corpus: 77 → 24 tokens). This is exactly equivalent: CLIP is causal, padded keys are masked in every block, and padded outputs are discarded. A startup self-test checks this in fp32 (relative error ~4e-7) and aborts if it fails. The token budget (§2.2) is still computed against the nominal 77 tokens, so batch sizes don't depend on caption length.
- **Last block's text stream computes K/V only.** Its attention output is discarded, so text queries there were dead compute with a dead `q_norm` parameter. The gradient-flow check caught this.
- **One fused adaLN GEMM** for all blocks' modulations, plus `torch.compile` with 4 static shapes warmed up before timing starts. Warm-up takes about 200s on the single-CPU worker; it's paid once per job.
- **Micro-batch = round(budget/seq), not floor.** Flooring gave 512 px only 94% of the token budget.
- **New fail-closed checks:** at step 20, any trainable parameter with no gradient aborts the run. A recompile counter is logged. A total wall-clock guard stops training cleanly before the worker's hard kill.
- **New validation views:**
  - a shared uniform-t grid, which removes the per-resolution timestep-shift confound so resolutions can be compared;
  - a text-conditioning gap (uncond − cond loss), which checks that the text pathway is actually used.
- **Single-GPU only.** `WORLD_SIZE > 1` refuses to launch; the FSDP path (§6) is not implemented yet.

Smoke result: balanced sampling over 769 images makes 64 px repeat the pool about 290× in 2.5k steps. The 64 px held-out loss bottoms out near step 1k and then rises; 256/512 are still improving at 2.5k. The conditioning gap turns negative (caption memorization). These are data-size effects, not loop bugs: see §2.2 risk and §8 O2.
