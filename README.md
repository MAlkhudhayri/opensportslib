# Benchmarking Modalities for Action Spotting (FWC2022): reproduction package

Everything behind the manuscript "Benchmarking Modalities for Action Spotting AI4Sports"
(Mohammed Alkhudhayri, KAUST / OpenSportsLab, Oct to Dec 2026): code, labels, every
training run's outputs, logs, and the exact commands. Large derived data (feature caches
and the 224p videos) is not in the package; its location on Ibex and the scripts that
rebuild it from the public releases are given below.

Companion files:

- `REPRODUCE.md`: manuscript table by table, which runs produced it and how to rerun them.
- `CODEX_INSTRUCTIONS.md`: step by step instructions for a fresh session (Codex or Claude)
  on Ibex or another machine.
- `results/RUN_INDEX.md`: all 179 runs, the exact `train.py` command and the test score.
- `notes/WORKLOG.md`: the full chronological lab log (1,000 lines), including the mistakes.

## Layout

```
code/headers/        feature extraction, labels and crosswalks, models, training, evaluation
code/headers/configs video configs (opensportslib E2E-Spot recipe)
code/jobs/           Slurm scripts with the exact submission arguments
code/spark/          the same video run packaged for a DGX Spark
code/relocate.sh     rewrites the hard-coded Ibex paths to your own
env/                 pip freeze of the training environment, opensportslib commit
labels/              every label file: PFF and FDP event releases, GAR10 mapping, per-class
                     per-game annotation dirs, video annotations, SN-GAR clip annotations
                     (the PFF source), raw FDP event data, the labelled skeleton clips
results/runs/        one directory per training run: best.pt, preds/, eval/, summary.json
results/video_runs/  the three E2E-Spot runs (void, clean FDP, PFF) and their scores
results/outputs/     rule based B0 results, the re-ranking and ensemble experiments
results/library_metric/  tracking rescored with the library's table metric (Table 14)
logs/                Slurm logs of every job
notes/               worklog, manuscript mirror, ladder tables, CVPR draft (tex + pdf)
data_manifest/       file lists and sizes of the large derived data left on Ibex
```

## Environment

Python 3.12.14, torch 2.9.1+cu128, numpy 2.5.3, h5py 3.16, opencv 5.0.0, timm 1.0.29,
torch-geometric 2.8.0, opensportslib at commit 06150f2 on branch `alkhudmk/fwc2022-events`
of the fork `MAlkhudhayri/opensportslib` (upstream base: merge of OpenSportsLab PR #64).
Full list in `env/osl_gpu_pip_freeze.txt`.

On Ibex the environment is `/ibex/user/alkhudmk/envs/osl_gpu` (a venv over
`/ibex/user/alkhudmk/envs/osl`). The important detail: the CUDA driver on the GPU nodes is
12.8, so torch must be the cu128 build; the cu130 build silently runs on CPU.

## Data

### Raw inputs (public)

- Skeletal tracking of all 64 matches: Hugging Face `OpenSportsLab/FWC2022-skeleton-headers`,
  revision `headers`, files `<game>/live_ball.h5` (50 Hz ball) and `<game>/live_joints.h5`
  (29 joints per player, FIFA player ids). About 6 GB per match; the extraction scripts
  stream one match at a time and delete the joints afterwards.
- FIFA FDP-2022 release: Hugging Face `KAUST-FRI/FDP-2022`, revision `events` (gated):
  `games/<Mxx>/FeedProgram.mp4` (1080p 25 fps Program Feed), `events.csv`,
  `synchronization.json`, and the top level `gar10.json` (FIFA events mapped to the ten
  SN-GAR classes). `labels/gar10.json` and `labels/FDP-2022-HF-README.md` are copies.
- PFF events: taken from the SoccerNet-GAR clip annotations
  (`labels/sngar_frames_annotations/annotations_{train,valid,test}.json`) and aligned to
  the tracking clock with `labels/release/crosswalk2.json`.

### Derived data on Ibex (not in the package, rebuildable)

| path on Ibex | what | size | built by |
|---|---|---|---|
| /ibex/user/alkhudmk/fwc2022/features/<game>.npz | field graph X[T,23,21], 25 fps, slots by ball distance | 14 GB | `jobs/extract_array.sh` -> `headers/extract_features.py` |
| /ibex/user/alkhudmk/fwc2022/features_v2/<game>.npz | same with per-frame player ids (identity ablation) | 15 GB | `jobs/extract_array_v2.sh` |
| /ibex/user/alkhudmk/fwc2022/skel/<game>.npz | 30-node skeleton of the nearest player | 11 GB | `jobs/extract_skel_array.sh` -> `headers/extract_skeleton.py` |
| /ibex/user/alkhudmk/fwc2022/skel_k4/<game>.npz | skeletons of the 4 nearest players (B7, B9) | 44 GB | `jobs/extract_skelk_array.sh` -> `headers/extract_skeleton_k.py --k 4` |
| /ibex/scratch/alkhudmk/fdp_video/224p/<game>.mp4 | Program Feed at 398x224, 25 fps, clean | 21 GB | `jobs/fdp_video_array.sh` |
| /ibex/user/alkhudmk/fwc2022/<game>/live_ball.h5 | ball tracks (kept for all games) | small | HF download |
| /ibex/user/alkhudmk/fwc2022/128083/live_joints.h5 | joints of the final (kept) | 6 GB | HF download |

`data_manifest/` lists every file with its size. Each extraction array takes about
10 minutes per match on a CPU node and streams the 6 GB joints file, so a full rebuild of
all caches is a few hours on 16 parallel tasks.

### Labels (in the package)

- `labels/release/FWC2022-PFF-events.{json,h5}` and `FWC2022-FDP-events.{json,h5}`:
  per match event lists on the tracking clock (UTC and tracking frame), ten PFF classes and
  fifteen FDP classes. `labels/release/README.md` documents the columns.
- `labels/release/FWC2022-skeleton-headers-x-FDP.{json,h5}`: the rule's header detections
  joined to FDP head events by player id and time.
- `labels/annotations/{pff,fdp,gar10}_annotations_<class>/<game>.json`: the per class, per
  game ground truth read by the evaluator (`pff_eval.score_games`). Built by
  `pff_labels.write_annotations`, `fdp_labels`, `gar10_labels`.
- `labels/video/annotations_{train,valid,test}.json` (GAR10 labels) and
  `annotations_pff_{train,valid,test}.json` (PFF labels): video spotting annotations on the
  video clock for opensportslib's E2E loader. Built by `build_fdp_video.py`,
  `build_pff_video.py`.
- `labels/clips/<game>.h5`: 100,102 labelled skeleton clips (xyz [N,101,30,3], FDP labels),
  the labelled skeleton dataset. Built by `build_skeleton_clips.py`.
- `labels/headers_annotations.json`, `labels/FWC2022-final-224p-Milli-OpenSportsLib.json`:
  the human header labels of the final (test game of sections 4 and 5).
- `labels/events_all.pkl`, `labels/FDP-2022-original-event-data.zip`: raw FDP event data
  and its parsed form (input of `fdp_crosswalk.py`, `fdp_labels.py`).

## Splits

- Sections 4 and 6 "main protocol": train on 56 matches with the rule's labels, validate on
  7, test on the final (128083) with the human labels.
- Everything on PFF, FDP or GAR10 labels: the SN-GAR game split, train 45 / valid 9 / test
  10 games, with the final held out of training (44 train games). The ten test games are
  133030 to 133041 (minus 133032 and 133033). Their PFF events are exactly the SN-GAR test
  events (13,689), so numbers are comparable with the group's SN-GAR video runs.

## Evaluators

- `code/headers/pff_eval.py` `score_games`: opensportslib's `evaluate` per game, tight
  average mAP over tolerances 1 to 5 s, averaged over test games (the "tight" columns of
  every tracking table), plus pooled AP, recall and precision at 1 s.
- Operating point ("thr"): per class threshold chosen on the validation games by F1;
  "all": unthresholded candidates.
- `code/headers/score_video_preds.py`: converts opensportslib's video predictions to the
  same per game scoring.
- `code/headers/score_tracking_library_metric.py`: the reverse, tracking candidates scored
  with the library's E2E table metric (AP at tolerances 0 to 4 s), used for Table 14.

## Known caveats (state them when citing the numbers)

- One seed for most configurations; three seeds exist for the sections 4 to 6 header
  ladder (`*_s0,_s1,_s2`) and two for B9 on PFF.
- `gar10_hier_b9_s0` was scored with `--eval-only` from its saved checkpoint after the
  training job hit the 9 h limit during evaluation (data load alone is 4 h for the
  hierarchical layout). Same checkpoint, same code; the log is in `logs/train/`.
- The first video run (`results/video_runs/e2e_10ep`) trained on frames corrupted by the
  Ibex ffmpeg modules and is void; it is kept only as the record. See the worklog entry of
  2026-12-02 and the pixel check in `jobs/fdp_video_array.sh`.
- Video baselines are single seed, 10 epochs, the untuned library recipe.
- Table 14 excludes GOAL and HIGH PASS (188 and 89 PFF events in total).

## Ibex ffmpeg warning

Every `module load ffmpeg/*` build on Ibex (5.1 to 8.0) corrupts frames when scaling
yuv420p video to a smaller yuv420p; the output is magenta and green stripes while frame
counts and metadata look fine. Use the scaler flags in `jobs/fdp_video_array.sh`
(`flags=bicubic+bitexact+accurate_rnd+full_chroma_int`) or PyAV, and look at a frame.
