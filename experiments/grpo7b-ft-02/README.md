# GRPO Post-Training on Qwen2.5-7B-Instruct

`Qwen/Qwen2.5-7B-Instruct` is pre-cached in `HF_HOME` on the remote H100 worker.
Do not modify `math_data.py` or `eval_math.py`, and train strictly on the train split.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/grpo7b-ft-02/train_grpo.py"
```
