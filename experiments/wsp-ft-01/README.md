# Weight-Space Programming for Post-Training Plasticity (`Qwen/Qwen2.5-0.5B`)

`eval_adapt.py` (READ-ONLY) loads a `Qwen/Qwen2.5-0.5B` checkpoint and runs a locked 40-step SFT adaptation on unseen symbolic reasoning tasks (`seq_rule`, `bit_xor`, `poly_mod`), returning `post_adapt_accuracy` and `adapt_losses`.

## Goal
Build `program_weights.py` to transform/precondition `Qwen/Qwen2.5-0.5B` in weight space BEFORE `eval_adapt.py` runs — strictly WITHOUT training on `eval_adapt.py`'s held-out task families! Examples: FOMAML/Reptile meta-initialization on disjoint auxiliary tasks, spectral/SVD weight-matrix conditioning, dormant-neuron/rank restoration, curvature/Hessian preconditioning, or layerwise norm/scale sculpting.

Run on H100 via:
```bash
python scripts/run_gpu.py --gpu h100 --cmd "python experiments/wsp-ft-01/program_weights.py"
```
Save baseline vs. programmed `post_adapt_accuracy` and `adapt_losses` to `experiments/wsp-ft-01/metrics.json`.
