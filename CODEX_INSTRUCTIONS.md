# Instructions for a fresh reproduction session

You are reproducing the results of "Benchmarking Modalities for Action Spotting AI4Sports"
from this package. Read `README.md` and `REPRODUCE.md` first; this file is the ordered
checklist. Do not change the numbers in `notes/` or `results/`; write your own outputs to a
new directory and compare.

## 0. What you have

- `code/`: all scripts. `results/`: every run's checkpoint, predictions and scores.
  `labels/`: every label file. `logs/`: the Slurm log of every job.
- Not in the package: the feature caches and 224p videos (about 105 GB). On Ibex they are at
  the paths in `README.md`, readable by the `alkhudmk` account; ask for group read access
  or rebuild them (step 3).

## 1. Environment

On Ibex:

```bash
module load cuda/12.8 2>/dev/null || true
python3.12 -m venv osl_gpu && source osl_gpu/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
pip install -r env/osl_gpu_pip_freeze.txt --no-deps   # or install the key packages listed in README.md
git clone https://github.com/MAlkhudhayri/opensportslib.git && cd opensportslib && git checkout 06150f2 && pip install -e . && cd ..
```

Check `python -c "import torch; print(torch.cuda.is_available())"` on a GPU node. If it
prints False on a node with a 12.8 driver, the torch build is wrong (cu130 does this).

## 2. Point the code at your paths

```bash
bash code/relocate.sh /abs/path/to/this/package /abs/path/to/data /abs/path/to/scratch /abs/path/to/osl_gpu/bin/python
```

`data` must contain `features/`, `skel/`, `skel_k4/`, `features_v2/` (only for the identity
ablation), `<game>/live_ball.h5`, and the annotation directories (copy
`labels/annotations/*` there, or symlink). `scratch` must contain `224p/` and the files of
`labels/video/`. The script prints any path it could not rewrite.

## 3. Data

Fastest: copy or symlink the Ibex directories listed in `README.md` (features 14 GB,
skel 11 GB, skel_k4 44 GB, 224p 21 GB). Check against `data_manifest/*.txt` (file names and
sizes).

Rebuild from the public releases if needed (Slurm arrays, one match per task):

```bash
sbatch code/jobs/extract_array.sh        # features/   (field graph)
sbatch code/jobs/extract_skel_array.sh   # skel/       (nearest player skeleton)
sbatch code/jobs/extract_skelk_array.sh  # skel_k4/    (4 nearest skeletons)
sbatch code/jobs/fdp_video_array.sh      # 224p/       (needs access to KAUST-FRI/FDP-2022)
```

Each task downloads one match from Hugging Face (`hf auth login` first), extracts, deletes
the raw joints. The video array checks three frames of every output for the ffmpeg stripe
corruption and fails loudly if it sees it. Look at one frame yourself anyway.

## 4. Smoke test (15 minutes)

```bash
cd code/headers
python train.py --model b2 --protocol pff --label HEADER --graph field --iters 300 --val-every 300 --out /tmp/smoke_b2
```

Expect `[data] train 44 games`, a validation line, and a `summary.json` with
`test -> thr -> mean_tight_avg_mAP` around 0.7 (undertrained). This exercises the feature
cache, the PFF labels, the evaluator and the GPU.

## 5. Reproduce the headline tables (in order of cost)

1. Table 12 tracking rows (GAR10 labels), about 40 minutes each on a V100, B9 5 hours:
   ```bash
   for m in "b2 field" "b4 field"; do set -- $m; sbatch -J gar10_field_$1 code/jobs/train.sh --model $1 --protocol pff --label ALL --source gar10 --graph $2 --out runs/gar10_field_$1; done
   sbatch -J gar10_skel_b4 code/jobs/train.sh --model b4 --protocol pff --label ALL --source gar10 --graph skeleton --edge-type skeleton --out runs/gar10_skel_b4
   sbatch -J gar10_skel_b5 code/jobs/train.sh --model b5 --protocol pff --label ALL --source gar10 --graph skeleton --out runs/gar10_skel_b5
   sbatch -J gar10_hier_b9_s0 --mem=118G --time=14:00:00 code/jobs/train.sh --model b9 --protocol pff --label ALL --source gar10 --graph hier --out runs/gar10_hier_b9_s0
   ```
   Compare `runs/<name>/summary.json` with `results/runs/<name>/summary.json`. Expected
   means (thr): B2 73.2, field B4 69.3, skel B4 72.7, skel B5 67.8, B9 73.0.
2. Table 8 and Table 10: `bash code/jobs/submit_multiclass.sh`, `bash code/jobs/submit_fdp.sh`
   (edit the `cd` line or run after `relocate.sh`).
3. Table 12 video row (5.5 hours on a V100):
   ```bash
   sbatch -J fdp_video_e2e_10ep code/jobs/train_video.sh $PWD/code/headers/configs/fdp_video_ocv.yaml e2e_10ep_repro
   ```
   The library prints the per class table at the end of the log ("Avg mAP (across
   tolerances)": expect about 40). Then
   `python code/headers/score_video_preds.py <save_dir>/results_spotting_test.high_recall.json <out> --source gar10 --classes "PASS,HEADER,HIGH PASS,OUT,CROSS,THROW IN,SHOT,PLAYER SUCCESSFUL TACKLE,FREE KICK"`
   and expect a mean near 44.5. Use the `high_recall` file; the plain results JSON is
   empty after thresholding.
4. Table 14 (minutes, no GPU): `python code/headers/score_tracking_library_metric.py results/runs/all_field_b2 labels/video/annotations_pff_test.json --mode all`
   and compare with `results/library_metric/all_field_b2_pff.txt`.
5. Tables 4 to 6: the three seed ladders in `REPRODUCE.md` (each run 10 to 170 minutes).

## 6. What to report back

For each rerun: the run name, the GPU type, the `summary.json` mean (thr and all), and the
difference from the packaged number. Differences under 1 mAP for single seed runs are
expected (cudnn nondeterminism); larger ones are worth a message with the log attached.

## 7. Things that bit us (so they do not bite you)

- torch cu130 on the 12.8 driver runs on CPU without an error; check `cuda available`.
- Ibex ffmpeg modules corrupt scaled video (README). Never trust frame counts alone.
- Ibex caps memory at 120 GB per A100; the hierarchical layout needs 118 GB and 4 hours
  just to load, so give B9 14 hours or it times out during evaluation (we then scored it
  with `--eval-only`, which loads `best.pt` and the saved normalizer).
- `jobs/train.sh` runs `train.py` from `code/headers`, so `--out runs/<name>` lands in
  `code/headers/runs/`; an earlier mistake wrote to `headers/headers/runs`.
- The video annotation header must be
  `"labels": {"action": {"type": "single_label", "labels": [...]}}` or `check_config`
  fails at launch.
- opensportslib's `acc_grad_iter` accumulates across loader batches; batch 4 with
  acc_grad_iter 2 is the setting that fits a V100 (32 GB) with 100 frame clips and mixup.
