#!/bin/bash
# Train the three student models of the proposal on all of CC3M, then evaluate them.
# usage: GPU=1 EPOCHS=6 bash src/run_all.sh        (EPOCHS = epochs per compression stage)
#   p75 -> p50 : proposed (weight inheritance + affinity mimicking, two stages)
#   q75 -> q50 : ablation, inherited weights + one-hot CLIP loss (learned temperature)
#   r50        : ablation, random init + affinity mimicking, 2*EPOCHS (same number of steps)
# Optional: NSHARDS (use only the first N shards), PREFIX (run-name prefix), WARMUP (steps)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
: "${GPU:?set GPU}" "${EPOCHS:?set EPOCHS}"
BATCH=${BATCH:-256}
NSHARDS=${NSHARDS:-576}
PREFIX=${PREFIX:-}
WARMUP=${WARMUP:-2000}
ONLY=${ONLY:-p q r}          # which chains to run on this GPU: p, q, r
TAG=${ONLY// /}              # keeps the result files of parallel chains apart
SAMPLES=$((2905954 * NSHARDS / 576))
SHARDS="cc3m-train-{0000..$(printf %04d $((NSHARDS - 1)))}.tar"
BIG=TinyCLIP-ViT-61M-32-Text-29M
SMALL=TinyCLIP-ViT-40M-32-Text-19M
TEACHER=ViT-B-32@openai
COMMON=(--batch-size "$BATCH" --grad-checkpointing --workers 8 --lr 1e-4 --warmup "$WARMUP")
DISTILL=(--distillation-teacher "$TEACHER" --logit-scale 50)

for i in $(seq 0 $((NSHARDS - 1))); do
  f=$(printf 'data/cc3m/cc3m-train-%04d.tar' "$i")
  [ -f "$f" ] || { echo "CC3M incomplete: missing $f"; exit 1; }
done

last_ckpt() {  # newest checkpoint of a finished run
  ls "$ROOT/runs/$1/checkpoints"/epoch_*.pt | sort -V | tail -1
}

train() {  # name config epochs extra-args...
  local name=$PREFIX$1 config=$2 epochs=$3
  shift 3
  [ -f "runs/$name/DONE" ] && return 0
  for attempt in $(seq 1 30); do
    echo "$(date '+%F %T') $name attempt $attempt"
    # a rerun resumes from the newest checkpoint in runs/<name>
    if GPU=$GPU SAVE_FREQ=4000 bash src/train.sh "$name" "$config" "$SAMPLES" "$epochs" "$SHARDS" \
        "${COMMON[@]}" "$@" >> "out/train_$name.log" 2>&1 \
        && ! grep -q "ending training loss" "out/train_$name.log"; then
      touch "runs/$name/DONE"
      return 0
    fi
    sleep 600   # usually another user's job filled the shared GPU
  done
  echo "$name FAILED"
  exit 1
}

evaluate() {  # name config
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -W ignore src/eval_models.py \
    "$PREFIX$1=ckpt:$2:$(last_ckpt "$PREFIX$1")" --out "out/eval_${PREFIX}trained_$TAG.json" --speed \
    > "out/eval_$PREFIX$1.log" 2>&1 || echo "evaluation of $PREFIX$1 failed, see out/eval_$PREFIX$1.log"
}

inherit_from() { echo --pretrained-image-file "$1" --pretrained-text-file "$1"; }

# proposed model first, so that the main result exists even if later runs are cut short
has() { [[ " $ONLY " == *" $1 "* ]]; }
if has p; then
  train p75 $BIG "$EPOCHS" "${DISTILL[@]}" $(inherit_from $TEACHER); evaluate p75 $BIG
  train p50 $SMALL "$EPOCHS" "${DISTILL[@]}" $(inherit_from "$(last_ckpt "${PREFIX}p75")"); evaluate p50 $SMALL
fi
if has q; then
  train q75 $BIG "$EPOCHS" $(inherit_from $TEACHER); evaluate q75 $BIG
  train q50 $SMALL "$EPOCHS" $(inherit_from "$(last_ckpt "${PREFIX}q75")"); evaluate q50 $SMALL
fi
if has r; then
  train r50 $SMALL "$((2 * EPOCHS))" "${DISTILL[@]}"; evaluate r50 $SMALL
fi
echo "$(date '+%F %T') all runs finished"
