# GRPO Post-Training on Multi-Step Math

Implement a GRPO (Group Relative Policy Optimization) post-training script (`train_grpo.py`) for `Qwen/Qwen2.5-0.5B-Instruct` using `math_data.py` (train split only!) and maximize held-out accuracy measured by `eval_math.py`.

## Requirements
- Do not modify `math_data.py` or `eval_math.py`, and never train on the validation split.
- Measure baseline accuracy first, then run GRPO training on L4 (`python scripts/run_gpu.py --gpu l4 --cmd "python experiments/grpo-ft-02/train_grpo.py"`), evaluate post-training accuracy on `val`, and save `experiments/grpo-ft-02/metrics.json` with `baseline_val_accuracy`, `final_val_accuracy`, `mean_reward_history`, and `kl_history`.
