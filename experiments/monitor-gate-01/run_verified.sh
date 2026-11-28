#!/usr/bin/env bash
# Run one build on the shared GPU worker and verify the response belongs to THIS job (nonce check);
# retry up to 3 times. Usage (from repo root): bash experiments/monitor-gate-01/run_verified.sh <prompt> <tag> [extra args]
set -u
P=$1; T=$2; shift 2
for attempt in 1 2 3; do
  N=$(python -c "import secrets;print(secrets.token_hex(8))")
  mkdir -p /tmp/mg01_c61d22; LOG=/tmp/mg01_c61d22/run_${T}_${attempt}.log
  python scripts/run_gpu.py --gpu h100 --timeout 1200 --cmd "python experiments/monitor-gate-01/build_and_eval.py --prompt $P --with-stress --tag $T --nonce $N $* 2>&1 | grep -v -E 'Loading weights|falling back|warn_once|UserWarning'" > "$LOG" 2>&1
  if grep -q "RUN_NONCE=$N" "$LOG" && grep -q "\"run_nonce\": \"$N\"" experiments/monitor-gate-01/metrics_${T}.json 2>/dev/null; then
    echo "VERIFIED $T attempt=$attempt nonce=$N"; exit 0
  fi
  echo "UNVERIFIED $T attempt=$attempt (log $(wc -c < "$LOG") bytes) - retrying"
done
exit 1
