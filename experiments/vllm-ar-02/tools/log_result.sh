#!/usr/bin/env bash
# Usage: tools/log_result.sh <commit> <tok_s> <fidelity> <status> "<description>"
cd "$(dirname "$0")/../../.."
printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> experiments/vllm-ar-02/results.tsv
git add experiments/vllm-ar-02 && git commit -q -m "results: $4 $2 tok/s fid $3 — $5

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin exp/vllm-ar-02 2>&1 | grep -v "^remote:" ; git log --oneline -1
