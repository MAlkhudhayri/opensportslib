#!/bin/bash
#SBATCH --job-name=fwc_extract
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/extract/%A_%a.out
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=1-63%8
set -euo pipefail
GAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" /home/alkhudmk/ai4sports_semester2/headers/games_rest.txt)
ROOT=/ibex/user/alkhudmk/fwc2022
PY=/ibex/user/alkhudmk/envs/osl/bin
if [ -f $ROOT/features/$GAME.npz ]; then echo "$GAME already done"; exit 0; fi
$PY/hf download OpenSportsLab/FWC2022-skeleton-headers --repo-type dataset --revision headers \
  --include "$GAME/live_ball.h5" "$GAME/live_joints.h5" --local-dir $ROOT > /dev/null
$PY/python /home/alkhudmk/ai4sports_semester2/headers/extract_features.py $ROOT/$GAME $ROOT/features
rm -f $ROOT/$GAME/live_joints.h5    # keep only the small ball track
echo "$GAME OK"
