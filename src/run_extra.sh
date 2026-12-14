#!/bin/bash
# Two extra ablations, with the same budget as run_all.sh (same data, steps, batch, lr, seed).
# usage: GPU=3 EPOCHS=2 [NSHARDS=50 PREFIX=preview_ WARMUP=200 SOURCE=mobileclip] bash src/run_extra.sh p|t|o|s
#   p : first-k inheritance, 100% -> 75% -> 50% (the baseline of s, same budget)
# SOURCE=mobileclip cuts MobileCLIP-B instead of CLIP ViT-B/32 (chains p and s; use a PREFIX
# such as mc_ so that the run names differ)
#   t : plain loss with the temperature fixed to 1/50 (as in affinity mimicking), 100% -> 75% -> 50%
#       (t75 -> t50). Compared with q75 -> q50 it removes the learned-temperature confound of H2.
#   o : one cut, no intermediate stage: CLIP -> 50% directly with affinity mimicking, 2*EPOCHS
#       epochs (same number of steps as p75 -> p50). Tests "several small cuts beat one big cut".
#   s : as p75 -> p50, but before each stage the image tower of the source is reordered by
#       importance (src/importance_inherit.py), so inheritance keeps the top k units, not the
#       first k. SCORE=flap|act|taylor (default flap). COMPENSATE=1 also folds the mean output of
#       the dropped heads and neurons into the biases: that helps the untrained cut but not the
#       trained student (KET_QUA_SO_BO.md, 3 seeds), so it is off by default.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
: "${GPU:?set GPU}" "${EPOCHS:?set EPOCHS}"
WHICH=${1:?p, t, o or s}
BATCH=${BATCH:-256}
NSHARDS=${NSHARDS:-576}
PREFIX=${PREFIX:-}
WARMUP=${WARMUP:-2000}
SAMPLES=$((2905954 * NSHARDS / 576))
SHARDS="cc3m-train-{0000..$(printf %04d $((NSHARDS - 1)))}.tar"
BIG=TinyCLIP-ViT-61M-32-Text-29M
SMALL=TinyCLIP-ViT-40M-32-Text-19M
TEACHER=ViT-B-32@openai
SORT_SOURCE=teacher
if [ "${SOURCE:-clip}" = mobileclip ]; then
  BIG=MobileCLIP-B-75
  SMALL=MobileCLIP-B-50
  TEACHER=MobileCLIP-B@$ROOT/pretrained/mobileclip_b/open_clip_pytorch_model.bin
  SORT_SOURCE=mobileclip
fi
COMMON=(--batch-size "$BATCH" --grad-checkpointing --workers 8 --lr 1e-4 --warmup "$WARMUP")
DISTILL=(--distillation-teacher "$TEACHER" --logit-scale 50)
FIXED_TAU=(--logit-scale 50)

last_ckpt() { ls "$ROOT/runs/$1/checkpoints"/epoch_*.pt | sort -V | tail -1; }

train() {  # name config epochs extra-args...
  local name=$PREFIX$1 config=$2 epochs=$3
  shift 3
  [ -f "runs/$name/DONE" ] && return 0
  for attempt in $(seq 1 30); do
    echo "$(date '+%F %T') $name attempt $attempt"
    if GPU=$GPU SAVE_FREQ=4000 bash src/train.sh "$name" "$config" "$SAMPLES" "$epochs" "$SHARDS" \
        "${COMMON[@]}" "$@" >> "out/train_$name.log" 2>&1 \
        && ! grep -q "ending training loss" "out/train_$name.log"; then
      touch "runs/$name/DONE"
      return 0
    fi
    sleep 600
  done
  echo "$name FAILED"
  exit 1
}

evaluate() {  # name config
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -W ignore src/eval_models.py \
    "$PREFIX$1=ckpt:$2:$(last_ckpt "$PREFIX$1")" --out "out/eval_${PREFIX}extra_$WHICH.json" \
    > "out/eval_$PREFIX$1.log" 2>&1 || echo "evaluation of $PREFIX$1 failed, see out/eval_$PREFIX$1.log"
}

inherit_from() { echo --pretrained-image-file "$1" --pretrained-text-file "$1"; }

sorted_source() {  # source-spec student-config output: reorder the image tower of a source by importance
  [ -f "$3" ] && return 0
  local comp=(--compensate "$2")
  [ "${COMPENSATE:-0}" = 1 ] || comp=()
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -W ignore src/importance_inherit.py \
    "$1" --out "$3" --score "${SCORE:-flap}" "${comp[@]}" >> "out/sort_$PREFIX$WHICH.log" 2>&1 \
    || { echo "importance ordering of $1 failed, see out/sort_$PREFIX$WHICH.log"; exit 1; }
}

case $WHICH in
  p)
    train p75 $BIG "$EPOCHS" "${DISTILL[@]}" $(inherit_from $TEACHER); evaluate p75 $BIG
    train p50 $SMALL "$EPOCHS" "${DISTILL[@]}" $(inherit_from "$(last_ckpt "${PREFIX}p75")"); evaluate p50 $SMALL
    ;;
  t)
    train t75 $BIG "$EPOCHS" "${FIXED_TAU[@]}" $(inherit_from $TEACHER); evaluate t75 $BIG
    train t50 $SMALL "$EPOCHS" "${FIXED_TAU[@]}" $(inherit_from "$(last_ckpt "${PREFIX}t75")"); evaluate t50 $SMALL
    ;;
  o)
    train o50 $SMALL "$((2 * EPOCHS))" "${DISTILL[@]}" $(inherit_from $TEACHER); evaluate o50 $SMALL
    ;;
  s)  # absolute paths: train.sh runs from base_code/TinyCLIP/src
    sorted_source $SORT_SOURCE $BIG "$ROOT/runs/${PREFIX}s_source100.pt"
    train s75 $BIG "$EPOCHS" "${DISTILL[@]}" $(inherit_from "$ROOT/runs/${PREFIX}s_source100.pt"); evaluate s75 $BIG
    sorted_source "ckpt:$BIG:$(last_ckpt "${PREFIX}s75")" $SMALL "$ROOT/runs/${PREFIX}s_source75.pt"
    train s50 $SMALL "$EPOCHS" "${DISTILL[@]}" $(inherit_from "$ROOT/runs/${PREFIX}s_source75.pt"); evaluate s50 $SMALL
    ;;
esac
echo "$(date '+%F %T') $WHICH finished"
