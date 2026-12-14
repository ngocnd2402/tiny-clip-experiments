#!/bin/bash
# MobileCLIP-B as the source model: first-k (p) against importance-ordered (s) inheritance, same
# budget as the small-scale CLIP runs (50 shards, 2 epochs per stage). Runs the jobs one by one.
# usage: GPU=2 bash src/queue_mc.sh p:0 p:2        (chain:seed)
cd "$(dirname "$0")/.."
for job in "$@"; do
  chain=${job%:*}
  seed=${job#*:}
  prefix=mc_
  [ "$seed" = 0 ] || prefix=mc_seed${seed}_
  SOURCE=mobileclip NSHARDS=50 EPOCHS=2 WARMUP=200 PREFIX=$prefix SEED=$seed bash src/run_extra.sh "$chain"
done
echo "$(date '+%F %T') queue on GPU $GPU finished: $*"
