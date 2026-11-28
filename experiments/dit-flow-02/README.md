# Multi-Resolution Rectified-Flow DiT Trainer

Real captioned image dataset loader (`data_loader.py`) + `openai/clip-vit-base-patch32` text encoder available in HF cache on the remote H100 worker.

Run GPU training/evaluation via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/dit-flow-02/train.py"
```
