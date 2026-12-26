#!/bin/bash
#SBATCH --job-name=fdp_video
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/fdp_video/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-63%16
# Stream one game of the FDP-2022 Program Feed: download the 1080p mp4 from
# Hugging Face, transcode it to 398x224 at 25 fps (the layout the E2E spotting
# loader expects), verify, then delete the 1080p file.
set -eo pipefail
module load ffmpeg/7.0.1/gnu-12.2.0
PY=/ibex/user/alkhudmk/envs/osl/bin/python
ROOT=/ibex/scratch/alkhudmk/fdp_video
MAP=/home/alkhudmk/ai4sports_semester2/headers/gar10_games.json
read MID GID <<< $($PY -c "
import json,sys; g=json.load(open('$MAP')); k=sorted(g)[$SLURM_ARRAY_TASK_ID]; print(k, g[k]['gid'])")
OUT=$ROOT/224p/$GID.mp4
mkdir -p $ROOT/224p $ROOT/raw
if [ -s "$OUT" ] && [ -f "$ROOT/224p/$GID.ok" ]; then echo "$GID already done"; exit 0; fi
echo "task $SLURM_ARRAY_TASK_ID: $MID -> $GID  $(date)"
# hf_hub_download keeps the repo layout under local_dir, so the file lands at raw/games/<MID>/
RAW=$ROOT/raw/games/$MID/FeedProgram.mp4
[ -s "$ROOT/raw/$MID/FeedProgram.mp4" ] && { mkdir -p $ROOT/raw/games/$MID; mv -f $ROOT/raw/$MID/FeedProgram.mp4 $RAW; }
if [ ! -s "$RAW" ]; then
  $PY -c "
from huggingface_hub import hf_hub_download
hf_hub_download('KAUST-FRI/FDP-2022', 'games/$MID/FeedProgram.mp4', repo_type='dataset', revision='events', local_dir='$ROOT/raw')
" 2>&1 | grep -v "Warning\|warn" || true
fi
[ -s "$RAW" ] || { echo "download failed for $MID"; exit 1; }
ls -la "$RAW"
echo "transcode start $(date)"
# The cluster ffmpeg modules (5.1 to 8.0) corrupt every frame on the SIMD yuv420p->yuv420p scaler path
# (magenta/green stripes); bitexact scaling flags avoid it. Verified visually on 2026-12-02.
ffmpeg -y -v error -threads 8 -i "$RAW" -vf "scale=398:224:flags=bicubic+bitexact+accurate_rnd+full_chroma_int" -r 25 -an -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "$OUT.tmp.mp4"
mv -f "$OUT.tmp.mp4" "$OUT"
echo "transcode end $(date)"
# verify the frame count against the source and record it
$PY - <<PYEOF
import cv2, json
a = cv2.VideoCapture("$RAW"); b = cv2.VideoCapture("$OUT")
na, nb = int(a.get(cv2.CAP_PROP_FRAME_COUNT)), int(b.get(cv2.CAP_PROP_FRAME_COUNT))
fa, fb = a.get(cv2.CAP_PROP_FPS), b.get(cv2.CAP_PROP_FPS)
print("source frames", na, "fps", fa, "| 224p frames", nb, "fps", fb, "| width", int(b.get(cv2.CAP_PROP_FRAME_WIDTH)), "height", int(b.get(cv2.CAP_PROP_FRAME_HEIGHT)))
assert abs(na - nb) <= max(5, int(0.001 * na)), "frame count mismatch"
# pixel sanity: corrupted output is dominated by pure magenta and pure green rows
import numpy as np
bad = []
for t in (0.25, 0.5, 0.75):
    b.set(cv2.CAP_PROP_POS_FRAMES, int(nb * t)); ok, fr = b.read(); assert ok, "cannot read frame"
    r, g, bl = fr[..., 2].astype(int), fr[..., 1].astype(int), fr[..., 0].astype(int)
    mag = ((r > 180) & (bl > 180) & (g < 80)).mean(); grn = ((g > 180) & (r < 80) & (bl < 80)).mean()
    bad.append(mag + grn)
print("stripe fraction at 25/50/75%:", [round(x, 4) for x in bad])
assert max(bad) < 0.05, "frames look corrupted (stripe fraction %.3f)" % max(bad)
json.dump({"gid": "$GID", "mid": "$MID", "source_frames": na, "source_fps": fa, "frames": nb, "fps": fb}, open("$ROOT/224p/$GID.ok", "w"))
PYEOF
rm -f "$RAW"
rmdir $ROOT/raw/games/$MID 2>/dev/null || true
echo "done $GID $(date)"
