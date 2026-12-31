#!/bin/bash
# Usage: p3_queue.sh JOBFILE [STOP_EPOCH]. Runs "MODEL ARM SEED" lines one at a time; finished jobs are skipped, no job starts after STOP_EPOCH.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p logs/p3
while read -r job; do
  [ -n "$2" ] && [ "$(date +%s)" -gt "$2" ] && { echo "DEADLINE before: $job"; break; }
  log="logs/p3/${job// /_}.log"
  grep -qs '^DEV' "$log" && { echo "skip $job"; continue; }
  .venv/bin/python -m embedlab.p3 $job > "$log" 2>&1 < /dev/null && echo "$(date +%H:%M) $(grep '^DEV' "$log")" || { echo "FAILED $job"; tail -5 "$log"; }
done < "$1"
echo QUEUE_DONE
