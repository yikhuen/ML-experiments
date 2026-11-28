# ML Experiments

A modular workspace for running PyTorch, CUDA/Triton kernel optimization, diffusion/flow-matching training, and LLM post-training / interpretability experiments on remote GPUs, designed to be driven interactively or autonomously with Claude Code.

## Repository Layout

```text
ML-experiments/
├── README.md
├── SETUP.md                 # Environment, remote GPU worker, and Claude Code guide
├── pyproject.toml
├── scripts/
│   └── run_gpu.py           # CLI client to execute any experiment folder on a remote GPU
└── experiments/             # One isolated folder per experiment line (on its own branch)
    └── <experiment-name>/
        ├── README.md        # Task objective, hardware target, and success criteria
        ├── ...              # Starter code, benchmarks, training scripts, and configs
        └── metrics.json     # Generated evaluation/training metrics
```

## Working Rules per Experiment Line

To keep experiments reproducible and cleanly separated when running multiple sessions in parallel:

1. **One folder per experiment line**: Every experiment lives inside `experiments/<experiment-name>/` on its own git branch (`exp/<experiment-name>`). Never modify files outside your assigned experiment folder.
2. **Remote GPU execution**: Run training, evaluation, and CUDA/Triton benchmarks via:
   ```bash
   python scripts/run_gpu.py --gpu l4 --cmd "python experiments/<name>/train.py"
   python scripts/run_gpu.py --gpu a100 --cmd "python experiments/<name>/bench.py"
   ```
   Supported GPU tiers: `l4`, `a10g`, `a100`, `h100`.
3. **Commit and push frequently**: Commit and push to your experiment branch after initial design/planning, after each major implementation milestone, and after every remote GPU run so intermediate iterations and metrics are preserved in git history.

## Driving Experiments with Claude Code

See [SETUP.md](SETUP.md) for full setup instructions (Python environment, remote GPU backend, parallel branch isolation, and headless Claude Code commands).
