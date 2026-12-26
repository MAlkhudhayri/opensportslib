#!/bin/bash
#SBATCH --job-name=hdr_train
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/train/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
# usage: sbatch -J <name> jobs/train.sh --model b2 --protocol pseudo --out runs/<name> [...]
cd /home/alkhudmk/ai4sports_semester2/headers
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# PYBIN selects the env; osl_gpu carries a torch built for the cluster's CUDA 12.8 driver
PY=${PYBIN:-/ibex/user/alkhudmk/envs/osl_gpu/bin/python}
$PY -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())"
$PY train.py "$@"
