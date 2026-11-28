# Weight-Space Programming on `Qwen/Qwen3.5-9B`

`Qwen/Qwen3.5-9B` is pre-cached in `HF_HOME` on the remote H100 worker.

## Rules
- **DO NOT MODIFY** `eval_env_recon.py`.
- **EDIT FREELY**: `patch_weights.py` (and any inspection/probing helpers inside `experiments/wsp-q35-02/`).
- **STRICT ZERO-GRADIENT CONSTRAINT**: Do **not** use gradient descent, `.backward()`, `torch.optim`, `Trainer`, or LoRA/SFT training loops inside `patch_weights.py`. All improvements must come from **direct weight-space programming** (reading/analyzing weights and forward-pass activations on dev seeds `0..7`, then applying direct algebraic/surgical weight edits in `apply_weight_program(model, tokenizer)`).
- Run evaluation on H100 via:
  ```bash
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/wsp-q35-02/eval_env_recon.py"
  ```
