#!/bin/bash
#SBATCH --job-name=fwc_skel_k4_k4
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/extract/skelk_%A_%a.out
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=1-64%8
# Nearest-player skeleton graph for every match. Streams joints, extracts, deletes.
set -euo pipefail
GAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" /home/alkhudmk/ai4sports_semester2/headers/games_all.txt)
ROOT=/ibex/user/alkhudmk/fwc2022
PY=/ibex/user/alkhudmk/envs/osl/bin
if [ -f $ROOT/skel_k4/$GAME.npz ]; then echo "$GAME already done"; exit 0; fi
if [ ! -f $ROOT/$GAME/live_joints.h5 ]; then
  $PY/hf download OpenSportsLab/FWC2022-skeleton-headers --repo-type dataset --revision headers \
    --include "$GAME/live_ball.h5" "$GAME/live_joints.h5" --local-dir $ROOT > /dev/null
fi
$PY/python /home/alkhudmk/ai4sports_semester2/headers/extract_skeleton_k.py $ROOT/$GAME $ROOT/skel_k4 --k 4
[ "$GAME" != "128083" ] && rm -f $ROOT/$GAME/live_joints.h5
echo "$GAME OK"
