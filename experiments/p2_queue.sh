#!/bin/bash
# Usage: p2_queue.sh JOBFILE [STOP_EPOCH]. Runs "MODEL DATASET ARM LR SEED" lines one at a time; lines may be appended while it runs.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p logs/p2; i=0
while :; do
  i=$((i+1)); job=$(sed -n "${i}p" "$1")
  if [ -z "$job" ]; then i=$((i-1)); sleep 5; continue; fi
  [ "$job" = END ] && break
  [ -n "$2" ] && [ "$(date +%s)" -gt "$2" ] && { echo "DEADLINE before: $job"; break; }
  log="logs/p2/$(tr " /" "__" <<<"$job").log"   # slashes in a job must not become folders
  if grep -qs '^DEV' "$log"; then echo "skip $job"; continue; fi
  mod=embedlab.p2; args=$job
  [ "${job:0:1}" = "!" ] && { mod=embedlab.p2_negatives; args=${job:1}; }   # "!filter nfcorpus" prepares data
  .venv/bin/python -m $mod $args > "$log" 2>&1 && echo "$(date +%H:%M) $(grep '^DEV' "$log")" || { echo "FAILED $job"; tail -5 "$log"; }
done
echo QUEUE_DONE
