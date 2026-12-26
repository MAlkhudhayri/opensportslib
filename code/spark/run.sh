#!/bin/bash
# usage: bash spark/run.sh <config.yaml> <run id> [extra args for tools/training/localization.py]
set -eo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate
export RUN_ID=${2:-fdp_video_spark}
export FDP_ROOT=$PWD
export WANDB_MODE=offline
export WANDB_DIR=$PWD/runs/wandb
export OMP_NUM_THREADS=4
mkdir -p runs/$RUN_ID $WANDB_DIR
CFG=$(realpath "$1"); shift 2 || true
cd opensportslib
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python tools/training/localization.py --config "$CFG" "$@" 2>&1 | tee ../runs/$RUN_ID/train.log
