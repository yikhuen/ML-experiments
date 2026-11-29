# Worker / environment findings (`--gpu h100x8`)

## Hardware: the tier is HETEROGENEOUS
Jobs land on one of two machine types. Observed via `nvidia-smi` in-job:

| Reported by dispatcher | `nvidia-smi` says | VRAM/GPU | Total |
|---|---|---|---|
| `8x NVIDIA H100 80GB HBM3, 81559 MiB` | H100 80GB HBM3 | 80 GB | 640 GB |
| `8x NVIDIA H200, 143771 MiB` | H200 | 140 GB | 1123 GB |

=> **Everything must fit in the 80 GB/GPU case.** Do not size for H200.

Other: 32 vCPU, **1416 GB** host RAM (plenty for FSDP CPU param offload of a 245 GB model).

## Model: `Qwen/Qwen3.5-122B-A10B` is real and fully cached
`/cache/hf/hub/models--Qwen--Qwen3.5-122B-A10B`, 39 safetensors shards (~245 GB bf16).

Architecture `Qwen3_5MoeForConditionalGeneration` (`model_type: qwen3_5_moe`) -- it is a
**multimodal** (vision+video) **hybrid-attention MoE**:
- 48 text layers, `hidden_size` 3072, 256 experts, `moe_intermediate_size` 1024, 32 heads,
  `head_dim` 256, 2 KV heads, vocab 248320.
- `layer_types` alternates 3x `linear_attention` : 1x `full_attention`
  (`full_attention_interval: 4`) => only **12 of 48** layers have standard
  `self_attn.{q,k,v,o}_proj`; the other **36** use `linear_attn.{in_proj_a,in_proj_b,
  in_proj_qkv,in_proj_z,out_proj}` (gated-delta / conv1d state-space style).
- MoE experts are stored as **fused 3-D tensors** (`mlp.experts.gate_up_proj`,
  `mlp.experts.down_proj`) -- NOT `nn.Linear`, so plain LoRA/`all-linear` cannot target them.
  `mlp.shared_expert.{gate,up,down}_proj` *are* real Linears (48 each).
- Also carries a 27-block vision tower (`model.visual.*`) and an MTP head (`mtp.*`).
- Text weights live under the `model.language_model.*` prefix.

Supported by vLLM 0.34.0 (`Qwen3_5MoeForConditionalGeneration` is in the registry) and by
transformers 5.22.2.

### LoRA targeting consequence
`target_modules=all-linear` is a bad idea here (it would hit the vision tower + 48x shared
experts and produce adapters vLLM may not serve). We target exactly
`[q_proj, k_proj, v_proj, o_proj]`, which:
- matches only the 12 full-attention text layers (48 modules),
- collides with nothing in the vision tower (it uses `attn.qkv` / `attn.proj`) or MTP head,
- is the module set vLLM's LoRA path reliably serves -- required because `eval_mimo.py`
  loads the adapter through vLLM `LoRARequest` (and caps `max_lora_rank=64`, so rank <= 64).

## BLOCKER FOUND + FIXED: CUDA toolchain mismatch breaks all flashinfer JIT
The image has torch `2.14.0+cu130` (a CUDA 13.0 build) but puts **CUDA 12.4's** nvcc on PATH:

    $ which nvcc -> /usr/local/cuda/bin/nvcc   (release 12.4, V12.4.131)

`flashinfer/jit/core.py:781` unconditionally passes `--compress-mode=size`, which only
nvcc >= 12.8 understands. So every flashinfer JIT build fails:

    nvcc fatal   : Unknown option '--compress-mode=size'
    ninja: build stopped: subcommand failed.

vLLM reports this only as `RuntimeError: Engine core initialization failed`, which is what
killed the first baseline eval attempt (after 424 s of model loading).

**Fix:** a matching **CUDA 13.5** nvcc is bundled inside the torch wheel at
`site-packages/nvidia/cu13/bin/nvcc` (verified to accept `--compress-mode=size`). Pointing
`CUDA_HOME`/`PATH` at it makes vLLM start cleanly. Codified in `env_setup.sh`, which also
redirects the flashinfer/vLLM/inductor/triton caches onto the **writable** persistent
`/cache/hf` volume so JIT artifacts survive the ephemeral job containers.

## Timing budget (`--timeout` max 1200 s)
Loading the 245 GB model into vLLM TP=8 takes ~6-7 min, so a single job has only a few
minutes of headroom. Persistent compile caches matter.
