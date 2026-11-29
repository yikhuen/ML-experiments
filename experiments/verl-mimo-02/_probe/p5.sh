#!/usr/bin/env bash
# Probe 5: verl's PPO trainer is UNIMPORTABLE -- `No module named 'torchdata'`
# (ray_trainer.py:33 imports torchdata.stateful_dataloader.StatefulDataLoader at
# module top level). Decide how to fix it:
#   (a) is there network + a writable persistent target for pip?
#   (b) how much of torchdata does verl actually use? (-> can we stub it?)
#   (c) after fixing, does `verl.trainer.main_ppo` import cleanly, or are there
#       MORE missing modules behind it?
set -u
source experiments/verl-mimo-02/env_setup.sh

PYLIBS=/cache/hf/_pylibs
echo "##### (a) pip / network #####"
python -c "import torchdata" 2>&1 | tail -2
mkdir -p "$PYLIBS" && echo "PYLIBS writable: $(touch $PYLIBS/_w && echo yes && rm -f $PYLIBS/_w)"
timeout 180 pip install --quiet --target "$PYLIBS" torchdata 2>&1 | tail -15
echo "pip rc=$?"
ls "$PYLIBS" 2>/dev/null | head -20

echo "##### (b) what does verl use from torchdata? #####"
V=/usr/local/lib/python3.11/site-packages/verl
grep -rn "torchdata" $V --include=*.py | head -20
echo "--- StatefulDataLoader usage sites ---"
grep -rn "StatefulDataLoader" $V --include=*.py | head -20

echo "##### (c) does main_ppo import now? #####"
export PYTHONPATH="$PYLIBS:${PYTHONPATH:-}"
python - <<'EOF' 2>&1 | tail -30
import importlib, traceback
for mod in ["torchdata.stateful_dataloader", "verl.trainer.ppo.ray_trainer", "verl.trainer.main_ppo"]:
    try:
        importlib.import_module(mod)
        print(f"OK     {mod}")
    except Exception as e:
        print(f"FAIL   {mod}: {type(e).__name__}: {e}")
EOF

echo "##### (d) other things verl needs that may be absent #####"
python - <<'EOF'
for m in ["flash_attn","torchdata","peft","ray","vllm","tensordict","codetiming","omegaconf","hydra","pandas","pyarrow","safetensors"]:
    try:
        mod=__import__(m); print(f"OK   {m} {getattr(mod,'__version__','?')}")
    except Exception as e: print(f"MISS {m}: {type(e).__name__}")
EOF
