#!/bin/bash
#SBATCH --job-name=stage2_probs
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/train/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
cd /home/alkhudmk/ai4sports_semester2/headers
/ibex/user/alkhudmk/envs/osl/bin/python stage2.py probs --ckpt "${1:-runs/b4_pseudo_s0/best.pt}"
