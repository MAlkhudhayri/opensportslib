#!/bin/bash
#SBATCH --job-name=dl_fwc_final
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
# Game 128083 (WC22 final): the only game with human header labels.
/ibex/user/alkhudmk/envs/osl/bin/hf download OpenSportsLab/FWC2022-skeleton-headers \
  --repo-type dataset --revision headers \
  --include "128083/live_ball.h5" "128083/live_joints.h5" "headers_annotations.json" \
  --local-dir /ibex/user/alkhudmk/fwc2022
echo DONE
