# Speculative Decoding Optimization (`Qwen/Qwen3.8-27B`, 1x H100)

## Pre-cached Models on Remote `h100-vllm` Worker
- Target model: `Qwen/Qwen3.8-27B` (`qwen3_5` architecture, `vocab_size=248320`, includes native `mtp_num_hidden_layers=1` Multi-Token Prediction head!).
- Small sibling draft model: `Qwen/Qwen3.5-0.8B` (exact same `qwen3_5` architecture & `vocab_size=248320`, ~1.8 GB).

## Rules
- **DO NOT MODIFY** `eval_specdec.py`.
- **EDIT FREELY**: `spec_engine.py` (and any helper modules inside `experiments/spec-q38-03/`).
- Primary metric: **`output_tok_per_s`** (higher is better), strictly subject to **`fidelity_ok: true`** (`fidelity >= 0.80`, `exact_answer_acc >= 0.75`, `unique_output_ratio >= 0.95`).
- Ideas to explore (not exhaustive):
  - Native MTP speculative decoding (`speculative_config={"method": "mtp", "num_speculative_tokens": k}` for `k in {1, 2, 3, 4, 5}`)
  - Draft-model speculative decoding with cached `Qwen/Qwen3.5-0.8B` (and tuning `num_speculative_tokens`, draft quantization, `draft_tensor_parallel_size`)
  - N-gram / suffix-automaton speculative decoding (`method="ngram"` / `method="suffix"`)
  - CUDA graphs (`enforce_eager=False`), `compilation_config`, `enable_chunked_prefill`, `max_num_batched_tokens`, `kv_cache_dtype="fp8"`, `async_scheduling`, attention backend tuning, FP8 weight quantization (only if fidelity stays `>= 0.80` and `exact_answer_acc >= 0.75`!)
- **Iteration Loop**:
  1. Run unmodified baseline via `python scripts/run_gpu.py --gpu h100-vllm --timeout 720 --cmd "python experiments/spec-q38-03/eval_specdec.py"` and log row 0 in `experiments/spec-q38-03/results.tsv` (`commit\toutput_tok_per_s\tfidelity\texact_answer_acc\tstatus\tdescription`).
  2. Propose an experimental hypothesis, edit `spec_engine.py`, commit, run `eval_specdec.py` on `h100-vllm` (always pass `--timeout 720` since 27B weight load + CUDA graph compile takes ~4–5 min).
  3. Record every run in `results.tsv`. Keep commits that improve `output_tok_per_s` with `fidelity_ok: true`; revert regressions or fidelity failures. Push frequently!
  4. Run at least 5 distinct speculative-decoding / inference optimization iterations and make sure the final committed `spec_engine.py` reproduces the best passing `metrics.json`.
