#!/bin/bash
# Usage: run_queue.sh "NAME EXP LR SEED [extra train args]" ...   Trains then scores on dev, one GPU job at a time.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
for job in "$@"; do
  read -r name exp lr seed extra <<< "$job"
  tag=${name//\//_}
  if [ ! -f "experiments/dev/$tag.json" ]; then
    mkdir -p experiments/dev logs
    .venv/bin/python -m embedlab.train --name "$name" --exp "$exp" --lr "$lr" --seed "$seed" $extra > "logs/$tag.log" 2>&1 \
      && .venv/bin/python -m embedlab.evaluate --tags "$name" --out "dev/$tag.json" >> "logs/$tag.log" 2>&1 \
      || { echo "FAILED $name"; tail -5 "logs/$tag.log"; continue; }
  fi
  echo "$(date +%H:%M) $(grep -E '^fiqa dev' "logs/$tag.log" | tail -1)"
done
echo QUEUE_DONE
