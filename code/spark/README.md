# Running the FDP video baseline on the DGX Spark

Three steps on the Spark: get the data from Ibex, build the environment, run.
Everything below runs on the Spark itself. Replace `~/fdp` with any folder.

## 1. Data (from Ibex, once the transcode has finished)

The 224p videos are about 175 MB per game, roughly 11 GB for all 64.

```bash
mkdir -p ~/fdp && cd ~/fdp
# annotations + 224p videos + marker files
rsync -av --progress alkhudmk@ilogin.ibex.kaust.edu.sa:/ibex/scratch/alkhudmk/fdp_video/annotations_*.json ./
rsync -av --progress alkhudmk@ilogin.ibex.kaust.edu.sa:/ibex/scratch/alkhudmk/fdp_video/224p ./
# the library and our configs
rsync -av --exclude '.git' alkhudmk@ilogin.ibex.kaust.edu.sa:/home/alkhudmk/ai4sports_semester2/opensportslib ./
rsync -av alkhudmk@ilogin.ibex.kaust.edu.sa:/home/alkhudmk/ai4sports_semester2/spark ./
```

A partial copy is fine for a smoke test: the training file only needs the
games it lists, so `annotations_smoke_*.json` (one game) runs with a single
video present.

## 2. Environment (aarch64, CUDA 13 on the GB10)

```bash
cd ~/fdp && bash spark/setup.sh
```

`setup.sh` creates `~/fdp/venv`, installs the CUDA 13 aarch64 torch wheel,
OpenCV, timm and the library in editable mode, then prints a one-line check
that the GPU is visible.

## 3. Run

```bash
cd ~/fdp && bash spark/run.sh spark/fdp_video_spark.yaml fdp_video_spark_10ep
```

`run.sh` sets the run id, keeps Weights and Biases offline, and launches
`tools/training/localization.py`. Checkpoints, validation predictions and the
test results land in `~/fdp/runs/<run id>/`. The log prints one line per
epoch with train and validation loss, a validation mAP every epoch from
epoch 4, and at the end the per-class AP table at tolerances 0 to 8 s plus the
average, the same table format as the SN-GAR video rows. The recipe is the
library's own (10 epochs, 500k frames per epoch, effective batch 8). On an
Ibex V100 one epoch of 160 clips took 70 s, so expect roughly 35 to 45 min per
full epoch there; the Spark should be similar or faster. Send me the time of
the first `[Epoch 1/10]` line as soon as it prints.

To resume after an interruption, run the same command again with
`--weights ~/fdp/runs/<run id>/latest_checkpoint.pt` appended.

## What to send back

The folder `~/fdp/runs/<run id>/` (a few hundred MB): the results JSON, the
log, and `loss.json`. I score the predictions on Ibex with the same per-game
evaluator the tracking numbers use, so both modalities end up in one table.
