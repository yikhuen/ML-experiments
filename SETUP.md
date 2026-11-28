# Setup Guide: Driving ML / LLM / CUDA Experiments with Claude Code

This guide walks through setting up the repository, connecting a remote GPU worker, isolating parallel experiment lines into separate folders and git branches, and driving Claude Code autonomously.

---

## 1. Prerequisites

- **Git** with push access configured for this repository.
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).
- **Claude Code CLI** (`claude --version`), logged in via `claude auth login` (or `ANTHROPIC_API_KEY`).
- **Remote GPU backend** (e.g., Modal, RunPod, Lambda, or an internal GPU box) exposed behind an HTTP dispatch endpoint for `scripts/run_gpu.py`.

---

## 2. Local Environment Setup

```bash
git clone https://github.com/yikhuen/ML-experiments.git
cd ML-experiments

uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e .
```

*(On macOS/Linux use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.)*

---

## 3. Remote GPU Runner (`scripts/run_gpu.py`)

`scripts/run_gpu.py` packages the current working directory (skipping `.git`, `.venv`, caches, and large binary checkpoints), submits a command to `GPU_WORKER_URL` (default `http://127.0.0.1:18765`), executes it on the requested GPU tier (`l4`, `a10g`, `a100`, `h100`), prints stdout/stderr/timing, and syncs back any small `.json`/`.csv`/`.log` output files.

Set the endpoint environment variable if your GPU dispatcher listens on a non-default URL:

```bash
export GPU_WORKER_URL="http://127.0.0.1:18765"
```

Verify connectivity with a quick smoke test:

```bash
python scripts/run_gpu.py --gpu l4 --cmd "nvidia-smi && python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'"
```

---

## 4. Isolating Each Experiment Line

When running multiple ML/CUDA experiments concurrently, keep each experiment line in **its own directory and branch** so concurrent Claude sessions never interfere with each other's git state or files:

```bash
# Example: create a clean single-branch checkout for one experiment line
EXP_NAME="fused-swiglu-a100"
git clone --single-branch --branch main https://github.com/yikhuen/ML-experiments.git "../work/${EXP_NAME}"
cd "../work/${EXP_NAME}"
git checkout -b "exp/${EXP_NAME}"
mkdir -p "experiments/${EXP_NAME}"
```

Place all starter files, configs, and scripts for that experiment inside `experiments/${EXP_NAME}/`.

---

## 5. Driving Claude Code Autonomously

### Single-Session Autonomous Run

Run Claude Code non-interactively with full structured JSONL output logging and autonomous permissions inside your isolated experiment checkout:

```bash
claude -p \
  --model opus \
  --effort high \
  --output-format stream-json \
  --verbose \
  --permission-mode bypassPermissions \
  "Work strictly inside experiments/${EXP_NAME}/. Read README.md, implement the solution, benchmark it using python scripts/run_gpu.py --gpu a100 ..., and iterate until all targets pass. Commit and push to branch exp/${EXP_NAME} after every milestone and GPU run."
```

Useful flags:
- `--model opus` / `--model fable` / `--model sonnet`: select target model.
- `--effort medium|high|xhigh`: control reasoning effort per run.
- `--safe-mode`: disable local user plugins/hooks for clean, reproducible runs.
- `--session-id <uuid>` + `--resume <uuid>`: drive multi-turn follow-up iterations on the same session while reviewing GPU logs and git diffs between turns.
- `--output-format stream-json --verbose --forward-subagent-text`: record full event streams (messages, tool calls, tool outputs, token usage, timing).

### Running Multiple Experiment Lines in Parallel

1. Give each experiment its own isolated checkout directory (`../work/<exp-1>`, `../work/<exp-2>`, ...) and branch (`exp/<exp-1>`, `exp/<exp-2>`, ...).
2. Launch 4–6 concurrent headless `claude -p` processes (one per checkout), piping each session's `stream-json` stdout to a separate log directory outside the git checkout.
3. Inspect each branch's commits, `metrics.json`, and remote GPU outputs as experiments finish, then merge completed experiment folders back to `main` via pull requests or fast-forward merges.

---

## 6. Recommended Commit Hygiene for Agents

Include explicit git workflow guidance in every experiment prompt:
- Only stage files inside `experiments/<experiment-name>/` (never commit checkpoints or `.pt`/`.safetensors` weights).
- Commit and push after design docs, initial implementations, each remote GPU benchmark/training run, and final verified results.
