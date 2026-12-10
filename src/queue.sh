#!/bin/bash
# 1) preview of all models on the first 50 shards; 2) wait for CC3M; 3) full runs.
# usage: GPU=1 setsid nohup bash src/queue.sh > out/queue.log 2>&1 &
cd "$(dirname "$0")/.."
: "${GPU:?set GPU}"
GPU=$GPU EPOCHS=2 NSHARDS=50 PREFIX=preview_ WARMUP=200 bash src/run_all.sh || echo "preview failed"
while [ "$(ls data/cc3m/cc3m-train-*.tar | wc -l)" -lt 576 ]; do
  if ! pgrep -f "^python3 -I src/download_cc3m" > /dev/null; then
    echo "$(date '+%F %T') restarting download"
    python3 -I src/download_cc3m.py --out data/cc3m --jobs 16 >> out/download_cc3m.log 2>&1
  fi
  sleep 600
done
echo "$(date '+%F %T') CC3M complete, starting full runs"
GPU=$GPU EPOCHS=3 bash src/run_all.sh
