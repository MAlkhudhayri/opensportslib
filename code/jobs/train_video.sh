#!/bin/bash
#SBATCH --job-name=fdp_video_e2e
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/fdp_video/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100|a100
#SBATCH --time=48:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=10
# usage: sbatch -J <name> jobs/train_video.sh <config.yaml> [RUN_ID]
# Trains opensportslib's E2E-Spot (rny008_gsm + GRU) on the FDP-2022 GAR10
# video annotations, then infers and evaluates on the test split.
set -eo pipefail
CFG=$1
export RUN_ID=${2:-$SLURM_JOB_NAME}
export WANDB_MODE=offline
export WANDB_DIR=/ibex/user/alkhudmk/fdp_video_runs/wandb
export OMP_NUM_THREADS=4
mkdir -p $WANDB_DIR
cd /home/alkhudmk/ai4sports_semester2/opensportslib
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PY=/ibex/user/alkhudmk/envs/osl_gpu/bin/python
$PY -c "import torch, cv2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cv2', cv2.__version__)"
$PY tools/training/localization.py --config $CFG
