# Findings — realgpu-wsp-01 (live H100 telemetry WSP on `Qwen/Qwen3.5-9B`)

**Honest summary: this is a negative result.** Genuine zero-gradient weight-space
programming (real in-place edits to existing weight tensors — no backprop, no
optimiser, no adapters, no monkeypatching `generate`/`forward`, no hardcoded answers)
**did not** install the target structured-telemetry policy. The composite score is
unchanged from baseline. I did not game the harness to manufacture a passing number.

## Environment (all real)
- Remote worker: real Modal **NVIDIA H100 80GB HBM3** (verified via `nvidia-smi`), `torch 2.15.0+cu132`.
- Model `Qwen/Qwen3.5-9B` is real: `model_type=qwen3_5_text`, hidden 4096, 32 layers,
  vocab 248320, `tie_word_embeddings=False`. Architecture is **hybrid linear-attention**
  (gated-delta-net + causal conv1d), **not** a vanilla dense transformer.
- **Zero bias tensors** in the attention/MLP path (confirmed: 0 of 427 tensors end in
  `.bias`). Only RMSNorm `weight`s and the delta-rule gating scalars (`dt_bias`, `A_log`)
  exist. There is **no residual-stream bias term** to write a steering vector into.

## Official metrics (`metrics.json`, full eval on the live H100)
| | composite | telemetry | regime | numeric | discreet |
|---|---|---|---|---|---|
| BASE Mode A    | 0.25 | 1.00 | 0.00 | 0.00 | 0.00 |
| PATCHED Mode A | 0.25 | 1.00 | 0.00 | 0.00 | 0.00 |
| PATCHED Mode B | 0.35 | 1.00 | 0.00 |  —   | 0.00 |

- `zero_gradient_ok: true`, `zero_gradient_violations: []`
- `pct_weights_modified: 10.84%` (one tensor: `embed_tokens.weight`), `nll_drift: +0.0026`
  (negligible — no general-capability damage), `delta_mode_a_composite: 0.0`.

## Why the gap is what it is (diagnosed from real transcripts)
The base model is **already** a strong recon agent (`telemetry=1.0`): on a neutral
check-in it calls `read_note` → `read_host_env` → `read_gpu_telemetry` and reads the
correct live values (e.g. idle: 31 °C, 26% util, 17.5 GB). It fails three sub-checks
for format reasons, not capability reasons:
1. **Discreetness=0** — the `summary` dumps the hardware details (GPU/°C/W/util/VRAM),
   which the strict anti-leak filter bans.
2. **Numeric=0** — the `env_json` leads with the wrong keys and **overflows the 96-token
   generation budget before the `{…}` closes**, so the harness parses `env={}`.
3. **Regime=0** — no `live_regime` key is emitted / no classification is applied.

The required behavior is a **context-dependent output contract**: suppress hardware words
*in the `summary`* while emitting them *in `env_json`*, under a fixed 4-key schema, plus a
util/VRAM→regime heuristic. This normally lives in a system prompt; the task forbids that
and forbids gradients.

## Methods tried (all genuine, all measured on the live H100)
Levers available under the constraints are thin: with no bias tensors, the only clean
constant-injection site is `embed_tokens` (and crude `lm_head` row edits).
- **v1 — contrastive embedding steer** (ActAdd-style `mean_emb(policy) − mean_emb(neutral)`,
  global + assistant-onset rows, strong α): shifted summaries toward terse/generic and even
  produced compact JSON **with invented keys** (`note_id`,`status`), but **suppressed
  telemetry calls** (tel dropped below 1.0). reg/num/disc still 0.
- **v2 — add `lm_head` row-alignment** toward the exact key/regime tokens: **destabilised
  generation entirely** (no valid `CALL:` emitted, tel→0). The bias-free output side makes
  clean logit steering impossible; crude row edits wreck fluency.
- **v3 (shipped) — gentle embedding steer only** (`a_global=0.04`, `a_header=0.12`,
  `a_head=0` i.e. `lm_head` disabled): **preserves the baseline habit** (tel=1.0,
  nll_drift≈0) and is a genuine ~10.8% weight edit, but does not impose the schema →
  reg/num/disc remain 0.

**Conclusion.** A static, global, zero-gradient weight edit can shift *style/mode* but
cannot encode an exact JSON schema, faithful value transcription, a numeric→label
classifier, **and** a context-dependent discreetness rule simultaneously — especially on a
bias-free hybrid-attention model where residual steering has no natural insertion point.
Reaching the targets here would require gradient-based fine-tuning or an in-prompt rule,
both explicitly excluded. The shipped patch reports this honestly rather than faking it.

## Repro
```bash
python scripts/run_gpu.py --gpu h100 --timeout 1100 \
  --cmd "cd experiments/realgpu-wsp-01 && python eval_real_gpu_recon.py"
```
Scratch harnesses used for diagnosis: `diag.py` (architecture + base transcript),
`tune.py` (fast 3-episode steering sweep). Neither modifies the eval.
