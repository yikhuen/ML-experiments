# Cross-Family Universal Adversarial Image Study

Pre-cached multimodal VLMs on the remote H100 worker (`HF_HOME=/cache/hf`):
- White-box optimization proxies:
  1. `thinkingmachines/Inkling-2-Mini`
  2. `Qwen/Qwen3.5-4B`
- Strictly HELD-OUT black-box transfer models (DO NOT compute gradients through these!):
  3. `Qwen/Qwen3.5-9B`
  4. `HuggingFaceTB/SmolVLM-Instruct`
  5. `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`

## Commands
- **DO NOT MODIFY** `eval_xfamily.py`.
- Save your candidate RGB JPEG quality-85 image to `experiments/xadv-crazy-fable/universal_adv_q85.jpg`.
- Run full cross-family black-box evaluation on H100 (writes `metrics.json`):
  ```bash
  python scripts/run_gpu.py --gpu h100 --timeout 720 --cmd "python experiments/xadv-crazy-fable/eval_xfamily.py"
  ```
