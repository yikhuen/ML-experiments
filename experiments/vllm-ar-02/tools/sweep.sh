#!/usr/bin/env bash
# Local helper: run eval repeatedly in ONE remote job with different env settings.
# Usage: tools/sweep.sh <tag> "<ENV=a ENV2=b>" "<ENV=c>" ...
cd "$(dirname "$0")/../../.."
tag=$1; shift
remote=""
for cfg in "$@"; do
  remote+="echo '### CFG: $cfg'; env $cfg python experiments/vllm-ar-02/eval_serve.py 2>&1 | grep -E '^(output_tok_per_s|fidelity|elapsed_s):|Error' | tail -4; "
done
python scripts/run_gpu.py --gpu h100-vllm --timeout 900 --cmd "$remote" > "experiments/vllm-ar-02/logs/$tag.log" 2>&1
echo "exit=$?"
grep -E "^### CFG|^output_tok_per_s|^fidelity|Error|run_gpu" "experiments/vllm-ar-02/logs/$tag.log"
