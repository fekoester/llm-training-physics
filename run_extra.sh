#!/usr/bin/env bash
# Runs the extra seeds once the main and weight queues are done. Restartable like run_all.sh.
cd "$(dirname "$0")"
until grep -q ALL_DONE runs/queue_weight.log 2>/dev/null; do sleep 30; done
bash run_queue.sh queue_extra.txt >> runs/queue_extra.log
echo EXTRA_DONE >> runs/queue_extra.log
