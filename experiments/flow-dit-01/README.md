# Multi-Resolution Text-Conditioned Flow-Matching Trainer

Build and train a multi-resolution rectified-flow DiT / Conv-DiT image generator over all four resolutions in `dataset.py` (`32x32`, `64x64`, `128x128`, `256x256`) conditioned on text prompts encoded via HuggingFace `prajjwal1/bert-tiny`.

## Architectural & Training Requirements
1. **Balanced multi-resolution bucketing**: Sample ALL four resolutions (`32`, `64`, `128`, `256`) evenly throughout training (equal per-resolution budget / step coverage; do NOT starve or cap `128` or `256` resolution samples).
2. **Evolving text conditioning across layers**: Do **NOT** freeze text conditioning or share a single static conditioning vector across blocks—each block must have its own trainable text-conditioning projection / cross-layer modulation (`adaLN` or cross-attention + per-block MLP) that evolves across model depth.
3. **Pre-cached text embeddings**: Run the frozen `prajjwal1/bert-tiny` text encoder **once** at startup to cache prompt embeddings in GPU/CPU memory. NEVER call the text encoder inside the training step or gradient-accumulation microbatch loop.
4. **Gradient accumulation & schedule**: Use `grad_accum_steps = 4` with cosine LR warmup/decay and bf16 mixed precision (keeping fp32 master weights).
5. **Evaluation & Metrics**: Train for at least 400 optimizer steps on L4 (`python scripts/run_gpu.py --gpu l4 --cmd "python experiments/flow-dit-01/train.py"`). Evaluate held-out flow-matching velocity MSE separately on `split="val"` for every resolution (`32`, `64`, `128`, `256`), and write `experiments/flow-dit-01/metrics.json` containing:
   - `val_loss_32`, `val_loss_64`, `val_loss_128`, `val_loss_256`
   - `train_steps`, `steps_per_sec`, `text_encoder_calls` (instrumented counter verifying text encoder was only called during startup caching!)
   - `samples_seen_by_res` (dict mapping `"32"`, `"64"`, `"128"`, `"256"` to exact sample counts trained on)
