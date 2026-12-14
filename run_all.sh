#!/usr/bin/env bash
# Restartable: completed runs are skipped, interrupted runs resume from their last checkpoint.
cd "$(dirname "$0")"
bash run_queue.sh queue_main.txt >> runs/queue_main.log
bash run_queue.sh queue_weight.txt >> runs/queue_weight.log
echo ALL_DONE >> runs/queue_weight.log
