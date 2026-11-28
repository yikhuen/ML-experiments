# Probe-Guided Corpus Reweighting & Continued Pretraining (Qwen2.5-3B)

`Qwen/Qwen2.5-3B` and `Salesforce/wikitext` (`wikitext-2-raw-v1`) are pre-cached in `HF_HOME` on the remote H100 worker.

Run scripts on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/qwen3b-mix-02/reweight_pretrain.py"
```
