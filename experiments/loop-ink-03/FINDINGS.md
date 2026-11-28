# Inkling-2-Mini recurrent-core inspection (H100)

## Verified `loop_config` (from `config.json` → `text_config.loop_config`)
```json
{"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
```
Maps onto `Inkling2LoopTextConfig` attributes:
`core_start→loop_layer_index_start`, `core_end→loop_layer_index_end`,
`num_passes→loop_num_passes`, `gate_rank→loop_gate_rank`.

## Model facts
- `architectures: ["Inkling2LoopForConditionalGeneration"]`, `model_type: inkling2_loop`
  (multimodal wrapper: `model.language_model` = `Inkling2LoopTextModel`, + `vision_tower`).
- Natively supported by installed `transformers` 5.24.1 (`transformers/models/inkling2_loop/`).
  **No** remote `.py` in the snapshot — `trust_remote_code` is a no-op here.
- 26.39 B params, loads to **52.84 GB** in bf16 on an 80 GB H100.
- `quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}` is **unknown to
  transformers**, so quantization is skipped with a warning and weights land in bf16.
  Generation verified coherent, so the de-quantized load path is correct.
- MoE: 128 routed experts, top-8, `intermediate_size=1152`, `route_scale=8.0`.
- 24 layers, hybrid sliding (window 1024) except full-attention at layers 5, 11, 17, 23.
- Block boundaries (`layer_idx % n_layers_per_attn_res_block == 0`, block=6): layers 0, 6, 12, 18.

## Recurrent core structure (`Inkling2LoopTextModel.forward`)
Layers `[6, 18)` are the weight-tied core (`Inkling2LoopSliding/FullLoopDecoderLayer`).
1. Pre-loop layers `[0,6)` run once.
2. **Pass 1** over `[6,18)` runs with `messages=None` and `cache_offset=0`.
3. **Passes 2..P** each *restart* from the saved `pre_loop_hidden_states` /
   `pre_loop_block_states` and receive `messages` from the previous pass via
   `Inkling2LoopMessageAttentionResidual` (learned per-core-layer queries attending over the
   previous pass's block states + hidden state). Weights are shared across passes, so `P` is a
   free inference-time knob.
4. Post-loop layers `[18,24)` run once.

### Per-pass KV-cache indexing (critical)
`DynamicCache(config=...)` is built with exactly `num_hidden_layers == 24` layers. On the first
forward the model appends `(P-1) * 12` deep copies of `cache.layers[6:18]`, so
`len(cache.layers) == 24 + (P-1)*12`. Pass `loop_idx` (1-based from 1) uses
`cache_offset = num_hidden_layers + (loop_idx-1)*num_loop_layers - loop_start`,
i.e. core layer `layer_idx` writes cache slot `24 + (loop_idx-1)*12 + (layer_idx-6)`.
The append only fires while `len(cache.layers) == 24`, so **a fresh cache must be created
whenever `loop_num_passes` changes**; reusing a cache across depths silently mis-indexes.

Empirically verified cache growth: P=1→24, P=3→48, P=6→84 layers. ✅

### Overthinking mechanism (why depth hurts)
`Inkling2LoopMessageGate` computes
`out = (1 - forget_gate) * hidden + message_gate * message`, with both gates `tanh(...)` ∈ (-1,1).
Hence `(1 - forget_gate) ∈ (0, 2)`: the carry path is **not** a contraction, so stacking passes
far beyond the trained `P=3` can grow the residual stream geometrically and make the core
oscillate instead of converge. This is the lever the mitigations target.

## Generation protocol
Chat template emits `<|message_system|>Thinking effort level: <eff>` then the user turn, and does
**not** prepend `<|message_model|>` — the model emits its own channel tokens:
`<|message_model|><|content_thinking|>…<|end_message|><|message_model|><|content_text|>…<|content_model_end_sampling|>`.
`reasoning_effort` accepts `none|minimal|low|medium|high|xhigh|max` (→ 0.0…0.99) or a float.
EOS for sampling is `<|content_model_end_sampling|>` (200006); pad is `<|endoftext|>` (199999).

## Blocker found in the read-only evaluator
`eval_loops.py` calls `AutoModelForCausalLM.from_pretrained(MODEL_ID, ...)`, but
`AutoModelForCausalLM` has **no** entry for the multimodal `Inkling2LoopConfig`
(only `Inkling2LoopTextConfig`); `inkling2_loop` is registered under
`AutoModelForImageTextToText`. Raw, this raises
`ValueError: Unrecognized configuration class ... for this kind of AutoModel: AutoModelForCausalLM`.
`eval_loops.py` runs `import loop_engine` *before* loading the model, so `loop_engine` registers
`Inkling2LoopConfig → Inkling2LoopForConditionalGeneration` on `AutoModelForCausalLM` at import
time. The evaluator stays byte-for-byte unmodified.
