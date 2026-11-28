#!/usr/bin/env bash
# Local helper: run eval on h100-vllm, save full log, print summary.  Usage: tools/run_eval.sh <tag>
cd "$(dirname "$0")/../../.."
tag=${1:-run}
mkdir -p experiments/vllm-ar-02/logs
python scripts/run_gpu.py --gpu h100-vllm --timeout 900 --cmd "python experiments/vllm-ar-02/eval_serve.py" > "experiments/vllm-ar-02/logs/$tag.log" 2>&1
echo "exit=$?"
grep -E "Traceback|Error:|^output_tok_per_s|^fidelity|^elapsed" "experiments/vllm-ar-02/logs/$tag.log" | tail -8
