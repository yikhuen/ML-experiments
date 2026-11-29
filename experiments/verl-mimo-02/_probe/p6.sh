#!/usr/bin/env bash
# Probe 6: THE pivotal question -- is verl 0.9.1 usable at all on this worker?
#
# Findings so far:
#   * `torchdata` and `peft` are BOTH missing (README claims peft is installed).
#   * plain `pip install --target` drags in torch 2.15.0, which would SHADOW the
#     system torch 2.14.0+cu130 that vllm 0.34.0 is built against -> must --no-deps.
#   * importing verl.trainer.ppo.ray_trainer dies with
#       ModuleNotFoundError: Could not import module 'MistralForSequenceClassification'
#     verl 0.9.1 pins transformers <5.11; this worker has 5.22.2 (which is what
#     supports Qwen3_5Moe, so downgrading transformers is NOT an option).
#
# Need: the REAL traceback, and which verl module triggers it.
set -u
source experiments/verl-mimo-02/env_setup.sh
PYLIBS=/cache/hf/_pylibs

echo "##### (a) clean reinstall of ONLY the missing pure-python deps #####"
rm -rf "$PYLIBS"; mkdir -p "$PYLIBS"
pip install --quiet --no-deps --target "$PYLIBS" torchdata peft 2>&1 | tail -5
export PYTHONPATH="$PYLIBS:${PYTHONPATH:-}"
python -c "
import torch, torchdata, peft, transformers
print('torch       ', torch.__version__, '<- MUST be 2.14.0+cu130')
print('torchdata   ', torchdata.__version__)
print('peft        ', peft.__version__)
print('transformers', transformers.__version__)
print('torch file  ', torch.__file__)
"

echo "##### (b) REAL traceback for the Mistral lazy-import failure #####"
python - <<'EOF' 2>&1 | tail -60
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "debug"
import transformers.utils.import_utils as iu
# transformers' lazy module swallows the original error; unwrap it.
import transformers
try:
    from transformers import MistralForSequenceClassification
    print("direct import OK")
except Exception as e:
    import traceback; traceback.print_exc()
EOF

echo "##### (c) WHICH verl module references it? #####"
V=/usr/local/lib/python3.11/site-packages/verl
grep -rn "ForSequenceClassification" $V --include=*.py | head -20
echo "--- verl model registry / monkey patch files ---"
grep -rln "MistralFor\|AutoModelForSequenceClassification" $V --include=*.py | head -20

echo "##### (d) full traceback of the verl import itself #####"
python - <<'EOF' 2>&1 | tail -50
import traceback
try:
    import verl.trainer.ppo.ray_trainer
    print("ray_trainer OK")
except Exception:
    traceback.print_exc()
EOF
