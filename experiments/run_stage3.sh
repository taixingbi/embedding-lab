#!/bin/bash
# Stage 3: select learning rates on dev, run seeds 1-2 for all arms, then the exploratory filtered-negative arm.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.select_lr > logs/stage3_jobs.txt || exit 1
grep -v '^E2f' logs/stage3_jobs.txt | tr '\n' '\0' | xargs -0 experiments/run_queue.sh
.venv/bin/python -m embedlab.filter_negatives > logs/filter.log 2>&1 || { echo "FAILED filter"; exit 1; }
grep '^E2f' logs/stage3_jobs.txt | tr '\n' '\0' | xargs -0 experiments/run_queue.sh
echo STAGE3_DONE
