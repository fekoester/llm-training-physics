#!/usr/bin/env bash
# Run every line of a queue file as `python3 -m ltp.train <line>`, two at a time (2 threads each).
# Skips runs whose log.json already exists, so the queue can be restarted.
q=$1
grep -v '^#' "$q" | grep -v '^$' | while read -r line; do
  out=$(echo "$line" | sed -E 's/.*--out ([^ ]+).*/\1/')
  [ -f "$out/log.json" ] && continue
  echo "$line"
done | xargs -P 2 -I{} sh -c 'o=$(echo "{}" | sed -E "s/.*--out ([^ ]+).*/\1/"); mkdir -p $o; python3 -m ltp.train {} >> $o.txt 2>&1; echo "done $o $?"'
