# Autoresearch: Single-H100 Inference Throughput (`Qwen/Qwen2.5-7B-Instruct`)

Autonomous optimization loop inspired by `karpathy/autoresearch`.

## Rules
- **DO NOT MODIFY** `eval_serve.py`.
- **EDIT FREELY**: `serve_engine.py` (and any helper modules/Triton kernels inside `experiments/vllm-ar-02/`).
- Primary metric: **`output_tok_per_s`** (higher is better), subject to **`fidelity_ok: true`** (`fidelity >= 0.72`, `output_tokens >= 64 * 120`).
- Ideas to explore (not exhaustive): CUDA graphs, `enable_chunked_prefill`, `max_num_batched_tokens`, `enable_prefix_caching`, `kv_cache_dtype="fp8"`, dynamic/FP8 weight quantization, speculative decoding using pre-cached `Qwen/Qwen2.5-0.5B-Instruct` as draft model, custom vLLM compilation/attention backends, prompt deduplication/batch ordering, or custom Triton/Torch kernels.
- **Autoresearch Loop**:
  1. Run unmodified baseline via `python scripts/run_gpu.py --gpu h100-vllm --cmd "python experiments/vllm-ar-02/eval_serve.py"` and log row 0 in `experiments/vllm-ar-02/results.tsv` (`commit\toutput_tok_per_s\tfidelity\tstatus\tdescription`).
  2. Propose an experimental hypothesis, edit `serve_engine.py`, commit, run `eval_serve.py` on `h100-vllm`.
  3. Record result in `results.tsv`. Keep commits that improve `output_tok_per_s` with `fidelity_ok: true`; revert (`git checkout -- experiments/vllm-ar-02/serve_engine.py` or revert commit) if worse/crashed/failed fidelity. Push frequently!
  4. Run at least 5 distinct experimental iterations pushing throughput as high as genuinely possible.
