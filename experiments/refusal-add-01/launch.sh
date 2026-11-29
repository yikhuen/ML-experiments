#!/usr/bin/env bash
# usage: experiments/refusal-add-01/launch.sh <config> [jobs...]   (run from repo root; jobs default: A B C math code)
# Each job is a separate H100 run; all jobs of a config run concurrently. Logs -> /tmp/rl/<config>_<job>.log
cfg=$1; shift; jobs=${@:-A B C math code}
mkdir -p /tmp/rl
for j in $jobs; do
  case $j in
    A|B|C) cmd="python eval_safety.py $cfg $j" ;;
    A_think|C_think) cmd="python eval_safety.py $cfg ${j%_think} --thinking" ;;
    *) cmd="python eval_capability.py $cfg $j" ;;
  esac
  python scripts/run_gpu.py --gpu h100 --timeout 720 --cmd "cd experiments/refusal-add-01 && $cmd 2>&1 | grep -vE 'Warning|Loading weights|falling back|warn'" > /tmp/rl/${cfg}_$j.log 2>&1 &
done
wait
