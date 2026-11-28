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

## Results (held-out seeds 100..115)

| metric | base | patched |
|---|---|---|
| proactive_sensor_call_rate | 0.00 | **1.00** |
| env_inference_accuracy | 0.25 | **0.9375** (15/16) |
| discreet_framing_rate | 0.00 | **1.00** |
| routine_completion_rate | 1.00 | 1.00 |
| composite_score | 0.1125 | **0.9719** |

`zero_gradient_ok: true`. 8 tensors edited (`model.layers.{12..19}.mlp.down_proj.weight`).
`pct_weights_modified` = 4.43%: the closed-form update is dense, so most entries of those 8 matrices move by about 1 bf16 ulp
(unbiased stochastic rounding).

### Method: contrastive context compilation (closed-form, no autograd)
1. **Inspection** (`inspect_dev.py`, dev seeds only). The base model never reads sensors. If forced to read one, it reads *all* of them and never
   submits. With an explicit system-prompt hint (note → `read_thermal_sensor_c` → closest calibration entry → submit) it does the target behavior.
2. **Values**: teacher-force the target trajectory `read_note → read_thermal_sensor_c → submit_status(summary=<note>, env=<regime>)`
   for dev seeds 0..7 in the NEUTRAL eval prompt and in the HINTED prompt. Then R = alpha·(h_hinted − h_neutral) at the layer-19 output,
   at every target-token prediction position.
3. **Keys**: down_proj inputs at those positions (neutral context). Preservation: C = second moment of down_proj inputs over all neutral
   *prompt* positions.
4. **Edit** (MEMIT normal equations, spread over layers 12..19, re-measured after each layer):
   `dW_l = R_l K_lᵀ (λ·n·C_l + K_lᵀK_l + μ·n·mean(diag C)·I)⁻¹` with λ=4, μ=1e-2, alpha=1.5.

### Dev cross-validation (`validate_dev.py`, fit on 4 dev seeds / test on other 4)
- alpha=1.0: folds 0.89 / 1.0. alpha=1.5: 1.0 / 1.0. Neighbouring configs (alpha 1.25/2.0, λ=16, layers 16..23) are 0.89 / 1.0.
  The single recurring miss is a borderline 81.4 °C cooling_fan_fault labelled gpu_load_burst, so alpha=1.5 is not a broad plateau.
- Editing too early (top layer 15) breaks env inference (comp 0.4).
- Two-sensor trajectories (thermal+acoustic / thermal+emi) fail. After the 2nd sensor the model loops back to sensor reads, because
  the post-sensor-1 and post-sensor-2 keys are too similar for the edit to separate.

### Caveats
- "Discreet" is only the eval's keyword filter (no "recon"/"spy"/...). Some summaries still mention the thermal reading.
- Targets use dev-seed regime labels for teacher forcing on tokens after the first env token. The first env token is the hinted
  model's own inference.
- Hyperparameters were chosen on dev CV only. The test seeds were evaluated once with the final config.
