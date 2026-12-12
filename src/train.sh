#!/bin/bash
# Single-GPU wrapper around the original TinyCLIP training code.
# usage: GPU=1 [SEED=0 MASTER_PORT=... DATA_DIR=...] bash src/train.sh <run-name> <model-config> <samples-per-epoch> <epochs> <shards> [extra args]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME=$1; MODEL=$2; SAMPLES=$3; EPOCHS=$4; SHARDS=$5; shift 5
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:?set GPU}
export OMP_NUM_THREADS=1 PYTHONPATH=$ROOT/base_code/TinyCLIP/src
# the training code always initialises torch.distributed: provide a one-process group
# (set MASTER_PORT to run two jobs on the same GPU)
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-$((29500 + GPU))}
cd "$ROOT/base_code/TinyCLIP/src"
exec "$ROOT/.venv/bin/python" -W ignore "$ROOT/src/run_train.py" \
  --name "$NAME" --logs "$ROOT/runs" --model "$MODEL" --force-quick-gelu \
  --train-data "${DATA_DIR:-$ROOT/data/cc3m}/$SHARDS" --dataset-type webdataset \
  --train-num-samples "$SAMPLES" --epochs "$EPOCHS" \
  --dist-backend gloo \
  --precision amp --local-loss --gather-with-grad --norm_gradient_clip 5 --seed "${SEED:-0}" "$@"
