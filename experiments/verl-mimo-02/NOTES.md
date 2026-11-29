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

## BLOCKER 2 FOUND + FIXED: flashinfer's LINK step (`cannot find -lcudart`)
Fixing the nvcc version (above) got flashinfer past *compilation* but it then died at
*linking*, which is what actually killed every vLLM startup:

    c++ ... -L<cu13>/lib64 -L<cu13>/lib64/stubs -lcudart -lcuda -o trtllm_mnnvl_comm.so
    /usr/bin/ld: cannot find -lcudart: No such file or directory

flashinfer hardcodes `$CUDA_HOME/lib64`, and the `nvidia/cu13` **pip** package does not
look like a CUDA toolkit:
1. its shared objects live in `lib/`, not `lib64/` -- so `-L<cu13>/lib64` points at a
   directory that does not exist at all;
2. even in `lib/`, pip ships only versioned sonames (`libcudart.so.13`); there is no
   unversioned `libcudart.so` dev symlink, which is exactly what `-lcudart` resolves; and
3. there is no `lib64/stubs/libcuda.so` (the driver stub exists only in the CUDA 12.4 tree).

**Fix:** `env_setup.sh` synthesizes a toolkit-shaped shim on the persistent volume
(`/cache/hf/_cuda_shim`): `bin`/`include`/`nvvm` symlinked from cu13, a real `lib64/` with
both the versioned sonames *and* the missing `libfoo.so` dev symlinks, plus the 12.4
`libcuda.so` stub for link time. Verified end to end: the `trtllm_mnnvl_comm` module that
was killing engine init now JIT-builds in **5.4 s**, and the artifact is cached on
`/cache` for later jobs.

## BLOCKER 3 FOUND + FIXED: `torchdata` and `peft` are MISSING from the image
`verl.trainer.main_ppo` could not even be **imported**, so no training run was ever
possible:

    ray_trainer.py:33: from torchdata.stateful_dataloader import StatefulDataLoader
    ModuleNotFoundError: No module named 'torchdata'

and `peft` (required for LoRA) is absent too, despite the experiment README listing it as
pre-installed.

The missing-`peft` failure is **badly disguised** -- transformers' lazy module reports it as

    ModuleNotFoundError: Could not import module 'MistralForSequenceClassification'

which reads like a transformers-version incompatibility (verl 0.9.1 pins
`transformers<5.11`; this image has 5.22.2, and 5.22.2 is what supports `Qwen3_5Moe`, so
downgrading is not an option). It is not: `verl/utils/model.py` imports that symbol,
transformers tries to resolve it, and the `ImportError` from the absent `peft` underneath
is re-reported under the symbol's name. **With `peft` present, verl 0.9.1 imports cleanly
against transformers 5.22.2.** Confirmed: `ray_trainer OK`.

**Fix:** `env_setup.sh` installs both into the persistent `/cache/hf/_pylibs` and puts it
on `PYTHONPATH`. It MUST use `--no-deps`: a plain `pip install torchdata` resolves
**torch 2.15.0** into the target dir, which then shadows the image's `torch 2.14.0+cu130`
that vLLM 0.34.0 is compiled against. Verified `torch.__version__ == 2.14.0+cu130` after
the install.

Also absent (harmless, verl degrades gracefully): `flash_attn` (hence
`use_remove_padding=False`), `torchtitan`, `veomni`, `nemo_automodel`, `megatron`.

## Plugging GAR into verl 0.9.1 without monkey-patching
`ray_trainer.compute_advantage()` has an if/elif over its built-in `AdvantageEstimator`
enum, but its final `else` resolves **any** other name through
`core_algos.get_adv_estimator_fn(name)` -> `ADV_ESTIMATOR_REGISTRY`. So a custom estimator
only needs `@core_algos.register_adv_est("mimo_gar")`, and the registry is populated by
import side effect -- the one real constraint is that the module must be imported **in the
driver process** (the one running `RayPPOTrainer.fit`) before step 1. `main_mimo_ppo.py`
does exactly that, then delegates to verl's hydra main unchanged.
`algorithm.adv_estimator` is a plain `str` with no validation, so no schema surgery.

## Timing budget (`--timeout` max 1200 s)
Loading the 245 GB model into vLLM TP=8 takes ~6-7 min, so a single job has only a few
minutes of headroom. Persistent compile caches matter.
