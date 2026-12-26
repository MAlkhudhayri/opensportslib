#!/bin/bash
#SBATCH --job-name=fwc_extract_v2
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/extract/v2_%A_%a.out
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=1-64%8
# Re-extract every match into features_v2 with per-frame slot identity (pid).
# Streams: download joints, extract, delete joints. Peak disk ~14 GB per task.
# features/ is left untouched because training jobs are reading it.
set -euo pipefail
GAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" /home/alkhudmk/ai4sports_semester2/headers/games_all.txt)
ROOT=/ibex/user/alkhudmk/fwc2022
PY=/ibex/user/alkhudmk/envs/osl/bin
if [ -f $ROOT/features_v2/$GAME.npz ]; then echo "$GAME already done"; exit 0; fi
if [ ! -f $ROOT/$GAME/live_joints.h5 ]; then
  $PY/hf download OpenSportsLab/FWC2022-skeleton-headers --repo-type dataset --revision headers \
    --include "$GAME/live_ball.h5" "$GAME/live_joints.h5" --local-dir $ROOT > /dev/null
fi
$PY/python /home/alkhudmk/ai4sports_semester2/headers/extract_features.py $ROOT/$GAME $ROOT/features_v2
[ "$GAME" != "128083" ] && rm -f $ROOT/$GAME/live_joints.h5   # keep the final's joints as before
echo "$GAME OK"
