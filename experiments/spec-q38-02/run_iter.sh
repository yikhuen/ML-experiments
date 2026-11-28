#!/usr/bin/env bash
# Usage (from repo root): bash experiments/spec-q38-02/run_iter.sh <tag> ['<SPEC_OVERRIDES json>'] ['ENV=val ...']
set -u
TAG="$1"; OVR="${2:-}"; ENVP="${3:-}"
D=experiments/spec-q38-02
mkdir -p "$D/runs" "$D/logs"
rm -f "$D/metrics.json"
if [ -n "$OVR" ]; then
  CMD="SPEC_OVERRIDES='$OVR' python $D/eval_specdec.py"
else
  CMD="python $D/eval_specdec.py"
fi
[ -n "$ENVP" ] && CMD="$ENVP $CMD"
python scripts/run_gpu.py --gpu h100-vllm --timeout 720 --cmd "$CMD" > "$D/logs/$TAG.log" 2>&1
RC=$?
echo "rc=$RC"
grep -E "^\[run_gpu\]|\[spec_engine\]|output_tok_per_s:|fidelity|exact_answer_acc:|elapsed_s:|Error|error:|Traceback" "$D/logs/$TAG.log" | grep -v "Autotun" | tail -25
if [ -f "$D/metrics.json" ]; then
  cp "$D/metrics.json" "$D/runs/$TAG.json"
  python -c "import json;m=json.load(open('$D/runs/$TAG.json'));print({k:m[k] for k in ['output_tok_per_s','fidelity','exact_prefix_32','exact_answer_acc','ref_exact_answer_acc','unique_output_ratio','output_tokens','fidelity_ok','load_s','elapsed_s']})"
fi
