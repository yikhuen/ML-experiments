#!/usr/bin/env bash
# Optimizer sweep (no generation). Usage: bash experiments/ink2-vis-01/sweep.sh NAME "ARGS" [NAME "ARGS" ...]
# Each config writes experiments/ink2-vis-01/sweeps/sweep_<NAME>.json
D=experiments/ink2-vis-01
mkdir -p "$D/sweeps"
NOISE='Loading weights|causal_conv1d|TRITON|warn_once|Unknown quantization|UserWarning|Consider using|rec = |out\['
while [ $# -ge 2 ]; do
  name=$1; cfg=$2; shift 2
  echo "### $name: $cfg"
  # shellcheck disable=SC2086
  python "$D/opt_image.py" --skip-gen $cfg --out "$D/sweeps/sweep_$name.json" 2>&1 | grep -v -E "$NOISE" \
    | grep -E 'grad check|step +(0|100|200|299) |optimization loop|summary|robust|Error|error' || true
done
