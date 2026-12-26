# Reproducing the manuscript, table by table

Run names refer to `results/runs/<name>` and `results/RUN_INDEX.md`, which holds the exact
`train.py` command of every run. All training commands are run from `code/headers` with the
environment and data paths of `README.md`; on Ibex, `code/jobs/train.sh` wraps them
(`sbatch -J <name> code/jobs/train.sh <train.py args> --out runs/<name>`). GPU: one V100 or
A100; the hierarchical layout (`--graph hier`) needs `--mem=118G`.

Defaults of `train.py` unless stated: 6,000 iterations, batch 64 clips of 64 frames at
25 fps, AdamW lr 1e-3 one-cycle, positive weight 5, validation every 1,000 iterations,
checkpoint on validation AP at 1 s (mean over classes for joint runs), per class F1
threshold on validation. One run takes 10 minutes (B2) to 5 hours (B9 hier, of which 4 h is
data loading) on a V100.

## Section 2, Table 1 (label sources)

Counts from `labels/headers.json` (rule output), `labels/headers_annotations.json` (human
labels of the final), `labels/release/FWC2022-PFF-events.json` (PFF). `pff_timing.py`
measures the 167 ms shift of PFF headers against the human labels.

## Section 3, Tables 2 and 3 (models and protocols)

`code/headers/models.py` (B1 to B9), parameter counts are printed by `train.py` and stored
as `params` in each `summary.json`.

## Section 4, Table 4 (rule derived labels, test on the human labelled final)

| row | runs |
|---|---|
| B0 rules | `results/outputs/b0_final/` (opensportslib `run_h5_header_rule_inference.py` with the configs in that folder) |
| rule re-scored with learned confidence | `results/outputs/rerank/` |
| B3 x B4 ensemble | `results/outputs/ensemble/` |
| B1, B2, B4 | `b1_pseudo_s{0,1,2}`, `b2_pseudo_s{0,1,2}`, `b4_pseudo_s{0,1,2}` |
| B3 edges full / none | `abl_b3_edge_full` (`b3_pseudo_s0`), `abl_b3_edge_full_s{1,2}`, `abl_b3_edge_none`, `abl_b3_edge_none_s{1,2}` |
| other edge and conv ablations (appendix) | `abl_b3_edge_*`, `abl_b3_conv_*`, `abl_b4_edge_*` |
| mechanism tests (feature zeroing) | `mech_*` (`--drop rel`, `--drop vel`) |
| human only protocol | `b{1,2,3,4}_human_s{0,1,2}` |

`code/headers/collect_results.py` rebuilds `notes/ladder.md` and `notes/ladder.csv` from
these outputs.

## Section 5, Table 5 and the significance table (independent PFF labels, headers)

| row | runs |
|---|---|
| B0 skeleton_recall | `results/outputs/` rule scores on the ten PFF test games (`pff_b0` on Ibex, `labels/annotations/pff_annotations_header`) |
| B1, B2 | `pff_b1`, `pff_b2` |
| B3 full / none | `pff_b3_full`, `pff_b3_none` |
| B4 (3 seeds) | `pff_b4`, `pff_b4_s1`, `pff_b4_s2` |
| B5, B6 | `pff_b5`, `pff_b6` |

Paired differences and the 95% interval over the ten test games come from the per game
`tight_avg_mAP` in each `summary.json` (`collect_results.py`, section "pff").

## Section 6 (nearest player, skeleton, seeds)

| table | runs |
|---|---|
| configuration x seeds (B4 field, B4 ball+nearest, B4 skeleton, B8 skeleton, B5 skeleton) | `pff_b4{,_s1,_s2}`, `pff_b4_slots2{,_s1,_s2}`, `skel_header_b4{,_s1,_s2}`, `skel_header_b8{,_s1,_s2}`, `skel_header_b5{,_s1,_s2}` |
| 22 players vs ball + nearest (B2, B4, B5, B6) | `pff_b2` vs `pff_b2_slots2`; `pff_b4` vs `pff_b4_slots2`; `pff_b5` vs `pff_b5_slots2`; `pff_b6` vs `pff_b6_slots2` (`--slots 2`); also `pff_b2_slots5` |
| identity consistent slots | `pff_b3_none_identity`, `pff_b4_identity` (`--identity`, features_v2) |
| per class skeleton table | `skel_<class>_b{3,4,5,6,8}` and the "best field" column from `pff_<class>_b{3_full,3_none,4_full}` |
| B7 learned selector | `skelk_<class>_b7` (`--graph skelk`) |

## Section 7.1, Table 8 (joint training, eight PFF classes)

`code/jobs/submit_multiclass.sh`, runs `all_field_b{1,2,3,4,5,6,8}`, `all_skel_b{4,5,6,8}`,
`all_skelk_b7`, `all_hier_b9_s0`, `all_hier_b9_s1`, `all_hier_b9_noframe`. Numbers are
`summary.json -> test -> <class> -> thr -> mean_tight_avg_mAP` (and `all`).

## Section 7.3, Tables 9 and 10 (FDP feed)

- Alignment checks: `code/headers/fdp_crosswalk.py` (per period offsets, written to
  `labels/release/fdp_crosswalk.json`) and the matching statistics printed by
  `fdp_labels.py` and `merge_skeleton_fdp.py`.
- Table 10: `code/jobs/submit_fdp.sh`, runs `fdp_field_b{2,4,5,8}`, `fdp_skel_b{4,5}`,
  `fdp_skelk_b7`, `fdp_hier_b9_s0` (`--source fdp`, 14 classes).

## Section 7.4, Table 11 (why)

Derived from Tables 8 and 10 and the actor-is-nearest statistic printed by
`gar10_labels.py` / `fdp_labels.py` (fraction of events whose actor is the player nearest
the ball).

## Section 7.5, Table 12 (video vs tracking on GAR10 labels, per game evaluator)

Tracking columns: `gar10_field_b2`, `gar10_field_b4`, `gar10_skel_b4`, `gar10_skel_b5`,
`gar10_hier_b9_s0` (`--source gar10`, nine classes; B9 evaluated with `--eval-only`).

Video column:

1. Videos: `code/jobs/fdp_video_array.sh` (download from `KAUST-FRI/FDP-2022`, transcode to
   398x224 at 25 fps with the bitexact scaler, pixel check).
2. Annotations: `python build_fdp_video.py` -> `labels/video/annotations_{train,valid,test}.json`.
3. Training: `sbatch -J fdp_video_e2e_10ep_clean code/jobs/train_video.sh
   code/headers/configs/fdp_video_ocv.yaml e2e_10ep_clean` (opensportslib
   `tools/training/localization.py`, 10 epochs, about 5.5 h on a V100). Output in
   `results/video_runs/e2e_10ep_clean/` (library table in the Slurm log
   `logs/fdp_video/fdp_video_e2e_10ep_clean_56910207.out`: Avg mAP 40.0).
4. Per game scoring: `python score_video_preds.py
   results/video_runs/e2e_10ep_clean/results_spotting_test.high_recall.json <out> --source gar10
   --classes "PASS,HEADER,HIGH PASS,OUT,CROSS,THROW IN,SHOT,PLAYER SUCCESSFUL TACKLE,FREE KICK"`
   -> `results/video_runs/score_test_10ep_clean/scores.json` (mean 44.5).

## Section 7.5, Table 13 (video AP at 1 s: FDP labels, PFF labels, SN-GAR reference)

- FDP column: library table of `e2e_10ep_clean` (log above, AP@2 frames = 1 s).
- PFF column: `python build_pff_video.py` -> `labels/video/annotations_pff_*.json`;
  `sbatch -J pff_video_e2e_10ep code/jobs/train_video.sh code/headers/configs/pff_video_ocv.yaml pff_10ep`;
  log `logs/fdp_video/pff_video_e2e_10ep_57076624.out` (Avg mAP 49.3); per game scores
  `results/video_runs/score_test_pff/scores.json` (mean 56.9 over eight classes).
- SN-GAR column: Merey's 100-epoch run, copied from the group's Slack table of 2026-08-11
  (not rerun here; the SN-GAR video release `OpenSportsLab/SNGAR-Action-Spotting-Video` is
  gated).

## Section 7.5, Table 14 (same metric: Merey's video vs tracking, PFF labels, eight classes)

`python score_tracking_library_metric.py results/runs/<run> labels/video/annotations_pff_test.json --mode all`
for `all_field_b2`, `all_hier_b9_s0` (and `all_field_b4`, `all_skel_b4`); outputs in
`results/library_metric/*_pff.txt`. The FDP counterpart uses `labels/video/annotations_test.json`
with the `gar10_*` runs (`*_fdp.txt`). Expected: B2 75.2, B9 74.1, field B4 72.3, skel B4
70.3 on PFF; B2 82.7, B9 81.9 on FDP.

## Expected numbers at a glance

| table | headline |
|---|---|
| 4 | B3 edges none 82.1 +- 0.6; rule 69.2 |
| 5 | B4 83.4, B5 82.1, B6 82.1, B0 61.0 (PFF headers) |
| 6 | skeleton B5 86.2 +- 0.3 (3 seeds) |
| 8 | field B2 mean 68.6; B9 68.3, best HEADER 86.3 and TACKLE 60.4 |
| 10 | field B2 63.1; B9 62.0, HEADER 80.0 |
| 12 | video 44.5; field B2 73.2; B9 73.0 |
| 13 | video 40.0 (FDP), 50.2 (PFF) vs 61.4 (Merey, SN-GAR) at 1 s |
| 14 | Merey video 65.2 vs B2 75.2, B9 74.1 |

Single seed runs reproduce to about +-1 mAP with the same seed on the same GPU type
(cudnn nondeterminism); the three seed rows give the spread to expect.
