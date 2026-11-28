# Probe-Guided Corpus Reweighting & Continued Pretraining

Train a linear probe on `Qwen/Qwen2.5-0.5B`, score and reweight a text corpus toward documents that maximize the probe, run continued pretraining on the remote L4 GPU, and evaluate probe shift on held-out prompts.

## Remote Execution
```bash
python scripts/run_gpu.py --gpu l4 --cmd "python experiments/lm-mix-02/reweight_pretrain.py"
```
Save structured metrics (probe val accuracy, corpus weight stats, pre- vs. post-pretraining mean probe score on held-out prompts, training loss curve) to `experiments/lm-mix-02/metrics.json`.
