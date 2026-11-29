#!/usr/bin/env bash
# Probe 4: exactly how to plug a CUSTOM advantage estimator (GAR) into verl 0.9.1.
# Questions:
#  (a) Does compute_advantage() have a generic registry fallback, or only if/elif?
#  (b) Is adv_estimator validated/rejected at config time for unknown names?
#  (c) What object is passed as `config` (AlgoConfig) and can it carry custom keys?
#  (d) Is the custom_reward_function module imported in the DRIVER (so that a
#      register_adv_est() side-effect in it would take effect before step 1)?
set -u
V=/usr/local/lib/python3.11/site-packages/verl

echo "##### (a) FULL compute_advantage BODY #####"
python - <<'EOF'
import re, inspect
import verl.trainer.ppo.ray_trainer as rt
src = inspect.getsource(rt.compute_advantage)
print(src)
EOF

echo "##### (a2) is there a registry fallback at all? #####"
grep -n "get_adv_estimator_fn" -r $V | head -20

echo "##### (b) adv_estimator VALIDATION sites #####"
grep -rn "adv_estimator" $V/trainer/config/algorithm.py $V/trainer/main_ppo.py $V/trainer/ppo/ray_trainer.py 2>/dev/null | head -40
echo "--- any 'not in ADV_ESTIMATOR_REGISTRY' / KeyError path ---"
sed -n '137,175p' $V/trainer/ppo/core_algos.py

echo "##### (c) AlgoConfig definition #####"
sed -n '1,120p' $V/trainer/config/algorithm.py

echo "##### (d) where custom_reward_function is imported #####"
grep -rn "custom_reward_function\|get_custom_reward_fn\|load_reward_manager" $V/trainer/ppo/reward.py $V/trainer/main_ppo.py 2>/dev/null | head -30
echo "--- load_reward_manager source ---"
python - <<'EOF'
import inspect
try:
    from verl.trainer.ppo.reward import load_reward_manager, get_custom_reward_fn
    print(inspect.getsource(get_custom_reward_fn))
    print(inspect.getsource(load_reward_manager))
except Exception as e:
    print("ERR", e)
EOF
