#!/bin/bash
# Full-scale runs (all of CC3M, EPOCHS epochs per compression stage) on two GPUs.
# usage: EPOCHS=3 bash src/queue_full.sh a 3    |    EPOCHS=3 bash src/queue_full.sh b 7
#   lane a: p75 -> p50 (proposed), then t75 -> t50 (plain loss, fixed temperature), then o50 (one cut)
#   lane b: q75 -> q50 (plain loss), then r50 (random init)
# Each lane first waits for its small-scale (preview) job on that GPU to end.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
LANE=${1:?a or b}; export GPU=${2:?gpu}; : "${EPOCHS:?set EPOCHS}"

case $LANE in
  a)
    until grep -qs preview_t50 out/eval_preview_extra_t.json || grep -qs FAILED out/extra_t.log; do sleep 60; done
    ONLY=p bash src/run_all.sh
    bash src/run_extra.sh t
    bash src/run_extra.sh o
    ;;
  b)
    until grep -qs preview_o50 out/eval_preview_extra_o.json || grep -qs FAILED out/extra_o.log; do sleep 60; done
    ONLY="q r" bash src/run_all.sh
    ;;
esac
echo "$(date '+%F %T') lane $LANE finished"
