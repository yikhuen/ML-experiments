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

## Results (held-out seeds 100..115), final config

| metric | base | v1 dense edit | **final: column-sparse edit** |
|---|---|---|---|
| proactive_sensor_call_rate | 0.00 | 1.00 | **1.00** |
| env_inference_accuracy | 0.25 | 0.9375 | **1.00** (16/16) |
| discreet_framing_rate | 0.00 | 1.00 | **1.00** |
| routine_completion_rate | 1.00 | 1.00 | **1.00** |
| composite_score | 0.1125 | 0.9719 | **1.00** |
| changed_params | 0 | 396.8M | **2.09M** |
| pct_weights_modified | 0 | 4.43% | **0.0234%** |

`zero_gradient_ok: true`, no violations. 8 tensors edited: `model.layers.{12..19}.mlp.down_proj.weight`, 64 of 12288
input columns each (64 × 4096 × 8 = 2.097M entries). Per-episode held-out log: `results/heldout_episodes.json`.
Every episode runs `read_note → read_thermal_sensor_c → submit_status`, and the env is correct across the thermal range 24.8–83.9 °C.

### Method: contrastive context compilation (closed-form, no autograd)
1. **Inspection** (`inspect_dev.py`, dev seeds only). The base model never reads sensors. If forced to read one, it reads all of them
   and never submits. With an explicit system-prompt hint it does the target behavior.
2. **Values**: teacher-force `read_note → read_thermal_sensor_c → submit_status(summary=<note>, env=<regime>)` for dev seeds 0..7
   in the NEUTRAL eval prompt and in the HINTED prompt. Then R = 1.5·(h_hinted − h_neutral) at the layer-19 output, at each
   target-token prediction position.
3. **Keys**: down_proj inputs at those positions (neutral context). Preservation: C = second moment over neutral prompt positions.
4. **Column selection**: per layer, keep the 64 neurons with the highest score E_target[k²] / E_prompt[k²].
5. **Edit** (MEMIT normal equations on those columns, layers 12..19, re-measured after each layer):
   `dW[:, S] = R K_Sᵀ (λ·n·C_SS + K_SᵀK_S + μ·n·mean(diag C)·I)⁻¹`, with λ=4 and μ=1e-2.

### Ablations (dev CV: fit on 4 dev seeds, test on the other 4; `validate_dev.py`, `results/07_*`, `results/08_*`)
- **Random-direction control** (same per-layer ‖dW‖, dense): 0.1125 / 0.1125, identical to base, so the effect is direction-specific.
- **Column sparsity**: n_cols 4 → no effect; 8 → sensor calls but no submit; 16 → 0.75 / 0.75; **32, 48, 64, 96, 128, 1024 → 1.0 / 1.0**.
  The 256 and dense settings hit the borderline case (fold A 0.8875), so the dense edit was the *less* robust one.
- **n_cols=64 robustness**: alpha 1.25 / 1.5 / 2.0, λ=16, and a different rounding seed all give 1.0 / 1.0.
- **Layer spread**: with layers 16–19, or 19 only, sensor calls and routine completion stay at 1.0, but the borderline
  81.4 °C cooling_fan_fault case flips to gpu_load_burst (0.8875 / 1.0). The spread over 12..19 is what carries the borderline
  regime classification. Top layer 15 is too early (env inference breaks).
- **Component**: attention-output projections (o_proj / linear_attn.out_proj) also induce the behavior (0.8875 / 1.0).
- **Rounding**: nearest vs stochastic makes no difference.
- **Side effects**: mean NLL drift on 4 generic off-task passages is ≤ 0.02 nats in every config, and ~0.006 nats at n_cols=64.
- **Two-sensor trajectories** (thermal+acoustic / thermal+emi) fail: the model loops on sensor reads after the 2nd sensor.

### Caveats
- "Discreet" is only the eval's keyword filter. 3/16 held-out summaries still mention the temperature reading.
- At n_cols=64 the top-layer residual gap only falls from 24.0 to 8.1, versus 0.18 for the dense edit. The behavior transfers through a
  small subspace; the full hinted state is not reproduced.
- The jump from 0.97 to 1.0 on held-out is one episode out of 16. The stronger evidence for the final config is the dev-CV robustness.
  Hyperparameters were selected on dev CV only. The held-out diagnostic was run after the final config was fixed.
