# Run index

Every training run under results/runs, the exact train.py command that produced it (reconstructed from the arguments saved in best.pt; defaults omitted: iters 6000, batch 64, clip 64, lr 1e-3, val-every 1000 (single class) or as in jobs/, pos-weight 5), and the test score in summary.json (mean over test games of the tight average mAP, 'thr' at the validation F1 threshold, 'all' unthresholded).

Run from code/headers with the data paths of README.md.

| run | command | protocol | label | test |
|---|---|---|---|---|
| abl_b3_conv_gat | `python train.py --model b3 --protocol pseudo --out runs/abl_b3_conv_gat` | pseudo |  | {'abl_b3_conv_gat': {'num_predictions': 781, 'mAP_per_delta' |
| abl_b3_conv_gen | `python train.py --model b3 --protocol pseudo --out runs/abl_b3_conv_gen` | pseudo |  | {'abl_b3_conv_gen': {'num_predictions': 753, 'mAP_per_delta' |
| abl_b3_conv_gin | `python train.py --model b3 --protocol pseudo --out runs/abl_b3_conv_gin` | pseudo |  | {'abl_b3_conv_gin': {'num_predictions': 1061, 'mAP_per_delta |
| abl_b3_conv_sageconv | `python train.py --model b3 --protocol pseudo --out runs/abl_b3_conv_sageconv` | pseudo |  | {'abl_b3_conv_sageconv': {'num_predictions': 654, 'mAP_per_d |
| abl_b3_edge_ball_distance | `python train.py --model b3 --protocol pseudo --edge-type ball_distance --out runs/abl_b3_edge_ball_distance` | pseudo |  | {'abl_b3_edge_ball_distance': {'num_predictions': 1071, 'mAP |
| abl_b3_edge_ball_knn | `python train.py --model b3 --protocol pseudo --edge-type ball_knn --out runs/abl_b3_edge_ball_knn` | pseudo |  | {'abl_b3_edge_ball_knn': {'num_predictions': 996, 'mAP_per_d |
| abl_b3_edge_ball_knn_s1 | `python train.py --model b3 --protocol pseudo --seed 1 --edge-type ball_knn --out runs/abl_b3_edge_ball_knn_s1` | pseudo |  | {'abl_b3_edge_ball_knn_s1': {'num_predictions': 1247, 'mAP_p |
| abl_b3_edge_ball_knn_s2 | `python train.py --model b3 --protocol pseudo --seed 2 --edge-type ball_knn --out runs/abl_b3_edge_ball_knn_s2` | pseudo |  | {'abl_b3_edge_ball_knn_s2': {'num_predictions': 1052, 'mAP_p |
| abl_b3_edge_distance | `python train.py --model b3 --protocol pseudo --edge-type distance --out runs/abl_b3_edge_distance` | pseudo |  | {'abl_b3_edge_distance': {'num_predictions': 1217, 'mAP_per_ |
| abl_b3_edge_full_s1 | `python train.py --model b3 --protocol pseudo --seed 1 --out runs/abl_b3_edge_full_s1` | pseudo |  | {'abl_b3_edge_full_s1': {'num_predictions': 2647, 'mAP_per_d |
| abl_b3_edge_full_s2 | `python train.py --model b3 --protocol pseudo --seed 2 --out runs/abl_b3_edge_full_s2` | pseudo |  | {'abl_b3_edge_full_s2': {'num_predictions': 3555, 'mAP_per_d |
| abl_b3_edge_knn | `python train.py --model b3 --protocol pseudo --edge-type knn --out runs/abl_b3_edge_knn` | pseudo |  | {'abl_b3_edge_knn': {'num_predictions': 3065, 'mAP_per_delta |
| abl_b3_edge_none | `python train.py --model b3 --protocol pseudo --edge-type none --out runs/abl_b3_edge_none` | pseudo |  | {'abl_b3_edge_none': {'num_predictions': 1046, 'mAP_per_delt |
| abl_b3_edge_none_s1 | `python train.py --model b3 --protocol pseudo --seed 1 --edge-type none --out runs/abl_b3_edge_none_s1` | pseudo |  | {'abl_b3_edge_none_s1': {'num_predictions': 947, 'mAP_per_de |
| abl_b3_edge_none_s2 | `python train.py --model b3 --protocol pseudo --seed 2 --edge-type none --out runs/abl_b3_edge_none_s2` | pseudo |  | {'abl_b3_edge_none_s2': {'num_predictions': 1119, 'mAP_per_d |
| abl_b4_edge_ball_knn | `python train.py --model b4 --protocol pseudo --edge-type ball_knn --out runs/abl_b4_edge_ball_knn` | pseudo |  | {'abl_b4_edge_ball_knn': {'num_predictions': 536, 'mAP_per_d |
| abl_b4_edge_distance | `python train.py --model b4 --protocol pseudo --edge-type distance --out runs/abl_b4_edge_distance` | pseudo |  | {'abl_b4_edge_distance': {'num_predictions': 514, 'mAP_per_d |
| abl_b4_edge_knn | `python train.py --model b4 --protocol pseudo --edge-type knn --out runs/abl_b4_edge_knn` | pseudo |  | {'abl_b4_edge_knn': {'num_predictions': 548, 'mAP_per_delta' |
| abl_b4_edge_none | `python train.py --model b4 --protocol pseudo --edge-type none --out runs/abl_b4_edge_none` | pseudo |  | {'abl_b4_edge_none': {'num_predictions': 659, 'mAP_per_delta |
| all_field_b1 | `python train.py --model b1 --protocol pff --label ALL --graph field --out runs/all_field_b1` | pff | ALL | thr 49.8 / all 61.6 (mean over 8 classes) |
| all_field_b2 | `python train.py --model b2 --protocol pff --label ALL --graph field --out runs/all_field_b2` | pff | ALL | thr 68.6 / all 77.2 (mean over 8 classes) |
| all_field_b3 | `python train.py --model b3 --protocol pff --label ALL --graph field --edge-type none --out runs/all_field_b3` | pff | ALL | thr 61.4 / all 70.2 (mean over 8 classes) |
| all_field_b4 | `python train.py --model b4 --protocol pff --label ALL --graph field --out runs/all_field_b4` | pff | ALL | thr 64.8 / all 74.7 (mean over 8 classes) |
| all_field_b5 | `python train.py --model b5 --protocol pff --label ALL --graph field --out runs/all_field_b5` | pff | ALL | thr 65.8 / all 75.6 (mean over 8 classes) |
| all_field_b6 | `python train.py --model b6 --protocol pff --label ALL --graph field --out runs/all_field_b6` | pff | ALL | thr 64.4 / all 73.9 (mean over 8 classes) |
| all_field_b8 | `python train.py --model b8 --protocol pff --label ALL --graph field --out runs/all_field_b8` | pff | ALL | thr 64.8 / all 75.2 (mean over 8 classes) |
| all_hier_b9_noframe | `python train.py --model b9 --protocol pff --label ALL --source pff --graph hier --no-frame --out runs/all_hier_b9_noframe` | pff | ALL | thr 66.0 / all 73.2 (mean over 8 classes) |
| all_hier_b9_s0 | `python train.py --model b9 --protocol pff --label ALL --graph hier --out runs/all_hier_b9_s0` | pff | ALL | thr 68.3 / all 76.2 (mean over 8 classes) |
| all_hier_b9_s0_quick | `python train.py --model b9 --protocol pff --label ALL --graph hier --out runs/all_hier_b9_s0_quick` | pff | ALL | thr 63.6 / all 72.7 (mean over 8 classes) |
| all_hier_b9_s1 | `python train.py --model b9 --protocol pff --label ALL --graph hier --seed 1 --out runs/all_hier_b9_s1` | pff | ALL | thr 66.8 / all 76.5 (mean over 8 classes) |
| all_skel_b4 | `python train.py --model b4 --protocol pff --label ALL --graph skeleton --edge-type skeleton --out runs/all_skel_b4` | pff | ALL | thr 63.2 / all 72.5 (mean over 8 classes) |
| all_skel_b5 | `python train.py --model b5 --protocol pff --label ALL --graph skeleton --out runs/all_skel_b5` | pff | ALL | thr 63.9 / all 72.0 (mean over 8 classes) |
| all_skel_b6 | `python train.py --model b6 --protocol pff --label ALL --graph skeleton --out runs/all_skel_b6` | pff | ALL | thr 63.7 / all 72.1 (mean over 8 classes) |
| all_skel_b8 | `python train.py --model b8 --protocol pff --label ALL --graph skeleton --out runs/all_skel_b8` | pff | ALL | thr 63.6 / all 72.5 (mean over 8 classes) |
| all_skelk_b7 | `python train.py --model b7 --protocol pff --label ALL --graph skelk --out runs/all_skelk_b7` | pff | ALL | thr 62.9 / all 71.6 (mean over 8 classes) |
| b1_human_s0 | `python train.py --model b1 --protocol human --out runs/b1_human_s0` | human |  | {'b1_human': {'num_predictions': 94, 'mAP_per_delta': {'1s': |
| b1_human_s1 | `python train.py --model b1 --protocol human --seed 1 --out runs/b1_human_s1` | human |  | {'b1_human': {'num_predictions': 95, 'mAP_per_delta': {'1s': |
| b1_human_s2 | `python train.py --model b1 --protocol human --seed 2 --out runs/b1_human_s2` | human |  | {'b1_human': {'num_predictions': 90, 'mAP_per_delta': {'1s': |
| b1_pseudo_s0 | `python train.py --model b1 --protocol pseudo --out runs/b1_pseudo_s0` | pseudo |  | {'b1_pseudo_s0': {'num_predictions': 1436, 'mAP_per_delta':  |
| b1_pseudo_s1 | `python train.py --model b1 --protocol pseudo --seed 1 --out runs/b1_pseudo_s1` | pseudo |  | {'b1_pseudo_s1': {'num_predictions': 1308, 'mAP_per_delta':  |
| b1_pseudo_s2 | `python train.py --model b1 --protocol pseudo --seed 2 --out runs/b1_pseudo_s2` | pseudo |  | {'b1_pseudo_s2': {'num_predictions': 1353, 'mAP_per_delta':  |
| b2_human_s0 | `python train.py --model b2 --protocol human --out runs/b2_human_s0` | human |  | {'b2_human_s0': {'num_predictions': 104, 'mAP_per_delta': {' |
| b2_human_s1 | `python train.py --model b2 --protocol human --seed 1 --out runs/b2_human_s1` | human |  | {'b2_human_s1': {'num_predictions': 99, 'mAP_per_delta': {'1 |
| b2_human_s2 | `python train.py --model b2 --protocol human --seed 2 --out runs/b2_human_s2` | human |  | {'b2_human_s2': {'num_predictions': 95, 'mAP_per_delta': {'1 |
| b2_pseudo_s0 | `python train.py --model b2 --protocol pseudo --out runs/b2_pseudo_s0` | pseudo |  | {'b2_pseudo_s0': {'num_predictions': 835, 'mAP_per_delta': { |
| b2_pseudo_s1 | `python train.py --model b2 --protocol pseudo --seed 1 --out runs/b2_pseudo_s1` | pseudo |  | {'b2_pseudo_s1': {'num_predictions': 759, 'mAP_per_delta': { |
| b2_pseudo_s2 | `python train.py --model b2 --protocol pseudo --seed 2 --out runs/b2_pseudo_s2` | pseudo |  | {'b2_pseudo_s2': {'num_predictions': 776, 'mAP_per_delta': { |
| b3_human_s0 | `python train.py --model b3 --protocol human --out runs/b3_human_s0` | human |  | {'b3_human_s0': {'num_predictions': 83, 'mAP_per_delta': {'1 |
| b3_human_s1 | `python train.py --model b3 --protocol human --seed 1 --out runs/b3_human_s1` | human |  | {'b3_human_s1': {'num_predictions': 96, 'mAP_per_delta': {'1 |
| b3_human_s2 | `python train.py --model b3 --protocol human --seed 2 --out runs/b3_human_s2` | human |  | {'b3_human_s2': {'num_predictions': 85, 'mAP_per_delta': {'1 |
| b3_pseudo_s0 | `python train.py --model b3 --protocol pseudo --out runs/b3_pseudo_s0` | pseudo |  | {'b3_pseudo_s0': {'num_predictions': 3156, 'mAP_per_delta':  |
| b3_pseudo_s1 | `python train.py --model b3 --protocol pseudo --seed 1 --out runs/b3_pseudo_s1` | pseudo |  | {'b3_pseudo_s1': {'num_predictions': 2647, 'mAP_per_delta':  |
| b3_pseudo_s2 | `python train.py --model b3 --protocol pseudo --seed 2 --out runs/b3_pseudo_s2` | pseudo |  | {'b3_pseudo_s2': {'num_predictions': 3531, 'mAP_per_delta':  |
| b4_human_s0 | `python train.py --model b4 --protocol human --out runs/b4_human_s0` | human |  | {'b4_human_s0': {'num_predictions': 81, 'mAP_per_delta': {'1 |
| b4_human_s1 | `python train.py --model b4 --protocol human --seed 1 --out runs/b4_human_s1` | human |  | {'b4_human_s1': {'num_predictions': 79, 'mAP_per_delta': {'1 |
| b4_human_s2 | `python train.py --model b4 --protocol human --seed 2 --out runs/b4_human_s2` | human |  | {'b4_human_s2': {'num_predictions': 76, 'mAP_per_delta': {'1 |
| b4_pseudo_s0 | `python train.py --model b4 --protocol pseudo --out runs/b4_pseudo_s0` | pseudo |  | {'b4_pseudo_s0': {'num_predictions': 553, 'mAP_per_delta': { |
| b4_pseudo_s1 | `python train.py --model b4 --protocol pseudo --seed 1 --out runs/b4_pseudo_s1` | pseudo |  | {'b4_pseudo_s1': {'num_predictions': 483, 'mAP_per_delta': { |
| b4_pseudo_s2 | `python train.py --model b4 --protocol pseudo --seed 2 --out runs/b4_pseudo_s2` | pseudo |  | {'b4_pseudo_s2': {'num_predictions': 532, 'mAP_per_delta': { |
| b7_smoke | `python train.py --model b7 --protocol pff --label HEADER --graph skelk --out runs/b7_smoke` | pff | HEADER | thr 68.5 / all 78.0 |
| b8_smoke | `python train.py --model b8 --protocol pff --label HEADER --graph skeleton --out runs/b8_smoke` | pff | HEADER | thr 75.5 / all 83.5 |
| fdp_field_b2 | `python train.py --model b2 --protocol pff --label ALL --source fdp --graph field --out runs/fdp_field_b2` | pff | ALL | thr 63.1 / all 72.6 (mean over 14 classes) |
| fdp_field_b4 | `python train.py --model b4 --protocol pff --label ALL --source fdp --graph field --out runs/fdp_field_b4` | pff | ALL | thr 59.5 / all 70.2 (mean over 14 classes) |
| fdp_field_b5 | `python train.py --model b5 --protocol pff --label ALL --source fdp --graph field --out runs/fdp_field_b5` | pff | ALL | thr 60.5 / all 70.1 (mean over 14 classes) |
| fdp_field_b8 | `python train.py --model b8 --protocol pff --label ALL --source fdp --graph field --out runs/fdp_field_b8` | pff | ALL | thr 61.7 / all 70.9 (mean over 14 classes) |
| fdp_hier_b9_s0 | `python train.py --model b9 --protocol pff --label ALL --source fdp --graph hier --out runs/fdp_hier_b9_s0` | pff | ALL | thr 62.0 / all 72.0 (mean over 14 classes) |
| fdp_skel_b4 | `python train.py --model b4 --protocol pff --label ALL --source fdp --graph skeleton --edge-type skeleton --out runs/fdp_skel_b4` | pff | ALL | thr 59.9 / all 69.4 (mean over 14 classes) |
| fdp_skel_b5 | `python train.py --model b5 --protocol pff --label ALL --source fdp --graph skeleton --out runs/fdp_skel_b5` | pff | ALL | thr 57.6 / all 67.9 (mean over 14 classes) |
| fdp_skelk_b7 | `python train.py --model b7 --protocol pff --label ALL --source fdp --graph skelk --out runs/fdp_skelk_b7` | pff | ALL | thr 55.3 / all 65.4 (mean over 14 classes) |
| gar10_field_b2 | `python train.py --model b2 --protocol pff --label ALL --source gar10 --graph field --out runs/gar10_field_b2` | pff | ALL | thr 73.2 / all 83.5 (mean over 9 classes) |
| gar10_field_b4 | `python train.py --model b4 --protocol pff --label ALL --source gar10 --graph field --out runs/gar10_field_b4` | pff | ALL | thr 69.3 / all 80.3 (mean over 9 classes) |
| gar10_hier_b9_s0 | `python train.py --model b9 --protocol pff --label ALL --source gar10 --graph hier --out runs/gar10_hier_b9_s0` | pff | ALL | thr 73.0 / all 83.0 (mean over 9 classes) |
| gar10_skel_b4 | `python train.py --model b4 --protocol pff --label ALL --source gar10 --graph skeleton --edge-type skeleton --out runs/gar10_skel_b4` | pff | ALL | thr 72.7 / all 80.5 (mean over 9 classes) |
| gar10_skel_b5 | `python train.py --model b5 --protocol pff --label ALL --source gar10 --graph skeleton --out runs/gar10_skel_b5` | pff | ALL | thr 67.8 / all 78.2 (mean over 9 classes) |
| mech_b1_full_novel | `python train.py --model b1 --protocol pseudo --drop vel --out runs/mech_b1_full_novel` | pseudo |  | {'mech_b1_full_novel': {'num_predictions': 1717, 'mAP_per_de |
| mech_b2_full_novel | `python train.py --model b2 --protocol pseudo --drop vel --out runs/mech_b2_full_novel` | pseudo |  | {'mech_b2_full_novel': {'num_predictions': 690, 'mAP_per_del |
| mech_b3_full_norel | `python train.py --model b3 --protocol pseudo --drop rel --out runs/mech_b3_full_norel` | pseudo |  | {'mech_b3_full_norel': {'num_predictions': 2127, 'mAP_per_de |
| mech_b3_full_novel | `python train.py --model b3 --protocol pseudo --drop vel --out runs/mech_b3_full_novel` | pseudo |  | {'mech_b3_full_novel': {'num_predictions': 2621, 'mAP_per_de |
| mech_b3_none_norel | `python train.py --model b3 --protocol pseudo --edge-type none --drop rel --out runs/mech_b3_none_norel` | pseudo |  | {'mech_b3_none_norel': {'num_predictions': 1365, 'mAP_per_de |
| mech_b3_none_novel | `python train.py --model b3 --protocol pseudo --edge-type none --drop vel --out runs/mech_b3_none_novel` | pseudo |  | {'mech_b3_none_novel': {'num_predictions': 880, 'mAP_per_del |
| pff_b1 | `python train.py --model b1 --protocol pff --out runs/pff_b1` | pff |  | thr 61.9 / all 74.6 |
| pff_b2 | `python train.py --model b2 --protocol pff --out runs/pff_b2` | pff |  | thr 73.4 / all 77.4 |
| pff_b2_slots2 | `python train.py --model b2 --protocol pff --label HEADER --slots 2 --out runs/pff_b2_slots2` | pff | HEADER | thr 80.8 / all 88.9 |
| pff_b2_slots5 | `python train.py --model b2 --protocol pff --label HEADER --slots 5 --out runs/pff_b2_slots5` | pff | HEADER | thr 77.7 / all 80.8 |
| pff_b3_full | `python train.py --model b3 --protocol pff --out runs/pff_b3_full` | pff |  | thr 75.3 / all 82.6 |
| pff_b3_none | `python train.py --model b3 --protocol pff --edge-type none --out runs/pff_b3_none` | pff |  | thr 79.6 / all 84.8 |
| pff_b3_none_identity | `python train.py --model b3 --protocol pff --label HEADER --identity --edge-type none --out runs/pff_b3_none_identity` | pff | HEADER | thr 74.4 / all 82.5 |
| pff_b4 | `python train.py --model b4 --protocol pff --out runs/pff_b4` | pff |  | thr 83.4 / all 88.0 |
| pff_b4_identity | `python train.py --model b4 --protocol pff --label HEADER --identity --out runs/pff_b4_identity` | pff | HEADER | thr 84.4 / all 87.8 |
| pff_b4_s1 | `python train.py --model b4 --protocol pff --label HEADER --graph field --seed 1 --out runs/pff_b4_s1` | pff | HEADER | thr 84.4 / all 88.0 |
| pff_b4_s2 | `python train.py --model b4 --protocol pff --label HEADER --graph field --seed 2 --out runs/pff_b4_s2` | pff | HEADER | thr 85.1 / all 88.4 |
| pff_b4_slots2 | `python train.py --model b4 --protocol pff --label HEADER --slots 2 --out runs/pff_b4_slots2` | pff | HEADER | thr 84.4 / all 89.0 |
| pff_b4_slots2_s1 | `python train.py --model b4 --protocol pff --label HEADER --graph field --slots 2 --seed 1 --out runs/pff_b4_slots2_s1` | pff | HEADER | thr 85.5 / all 88.9 |
| pff_b4_slots2_s2 | `python train.py --model b4 --protocol pff --label HEADER --graph field --slots 2 --seed 2 --out runs/pff_b4_slots2_s2` | pff | HEADER | thr 84.7 / all 88.7 |
| pff_b5 | `python train.py --model b5 --protocol pff --out runs/pff_b5` | pff |  | thr 82.1 / all 87.5 |
| pff_b5_slots2 | `python train.py --model b5 --protocol pff --label HEADER --slots 2 --out runs/pff_b5_slots2` | pff | HEADER | thr 84.2 / all 88.2 |
| pff_b5_smoke | `python train.py --model b5 --protocol pff --out runs/pff_b5_smoke` | pff |  | thr 73.9 / all 82.4 |
| pff_b6 | `python train.py --model b6 --protocol pff --out runs/pff_b6` | pff |  | thr 82.1 / all 87.7 |
| pff_b6_slots2 | `python train.py --model b6 --protocol pff --label HEADER --slots 2 --out runs/pff_b6_slots2` | pff | HEADER | thr 84.1 / all 88.1 |
| pff_b6_smoke | `python train.py --model b6 --protocol pff --out runs/pff_b6_smoke` | pff |  | thr 70.3 / all 79.6 |
| pff_cross_b3_full | `python train.py --model b3 --protocol pff --label CROSS --out runs/pff_cross_b3_full` | pff | CROSS | thr 66.1 / all 76.6 |
| pff_cross_b3_none | `python train.py --model b3 --protocol pff --label CROSS --edge-type none --out runs/pff_cross_b3_none` | pff | CROSS | thr 63.2 / all 69.9 |
| pff_cross_b4_full | `python train.py --model b4 --protocol pff --label CROSS --out runs/pff_cross_b4_full` | pff | CROSS | thr 69.8 / all 73.3 |
| pff_id_smoke | `python train.py --model b4 --protocol pff --label HEADER --identity --out runs/pff_id_smoke` | pff | HEADER | thr 70.5 / all 78.6 |
| pff_out_b3_full | `python train.py --model b3 --protocol pff --label OUT --out runs/pff_out_b3_full` | pff | OUT | thr 56.6 / all 70.5 |
| pff_out_b3_none | `python train.py --model b3 --protocol pff --label OUT --edge-type none --out runs/pff_out_b3_none` | pff | OUT | thr 59.4 / all 71.3 |
| pff_out_b4_full | `python train.py --model b4 --protocol pff --label OUT --out runs/pff_out_b4_full` | pff | OUT | thr 47.1 / all 58.3 |
| pff_pass_b3_full | `python train.py --model b3 --protocol pff --label PASS --out runs/pff_pass_b3_full` | pff | PASS | thr 77.3 / all 84.9 |
| pff_pass_b3_none | `python train.py --model b3 --protocol pff --label PASS --edge-type none --out runs/pff_pass_b3_none` | pff | PASS | thr 83.8 / all 86.4 |
| pff_pass_b4_full | `python train.py --model b4 --protocol pff --label PASS --out runs/pff_pass_b4_full` | pff | PASS | thr 80.5 / all 85.1 |
| pff_shot_b3_full | `python train.py --model b3 --protocol pff --label SHOT --out runs/pff_shot_b3_full` | pff | SHOT | thr 52.6 / all 62.6 |
| pff_shot_b3_none | `python train.py --model b3 --protocol pff --label SHOT --edge-type none --out runs/pff_shot_b3_none` | pff | SHOT | thr 48.6 / all 53.3 |
| pff_shot_b4_full | `python train.py --model b4 --protocol pff --label SHOT --out runs/pff_shot_b4_full` | pff | SHOT | thr 55.9 / all 62.4 |
| pff_throw_in_b3_full | `python train.py --model b3 --protocol pff --label THROW IN --out runs/pff_throw_in_b3_full` | pff | THROW IN | thr 74.2 / all 79.8 |
| pff_throw_in_b3_none | `python train.py --model b3 --protocol pff --label THROW IN --edge-type none --out runs/pff_throw_in_b3_none` | pff | THROW IN | thr 74.2 / all 77.9 |
| pff_throw_in_b4_full | `python train.py --model b4 --protocol pff --label THROW IN --out runs/pff_throw_in_b4_full` | pff | THROW IN | thr 77.6 / all 81.3 |
| skel_cross_b3 | `python train.py --model b3 --protocol pff --label CROSS --graph skeleton --edge-type skeleton --out runs/skel_cross_b3` | pff | CROSS | thr 62.8 / all 68.3 |
| skel_cross_b4 | `python train.py --model b4 --protocol pff --label CROSS --graph skeleton --edge-type skeleton --out runs/skel_cross_b4` | pff | CROSS | thr 36.2 / all 64.5 |
| skel_cross_b5 | `python train.py --model b5 --protocol pff --label CROSS --graph skeleton --edge-type skeleton --out runs/skel_cross_b5` | pff | CROSS | thr 61.9 / all 66.8 |
| skel_cross_b6 | `python train.py --model b6 --protocol pff --label CROSS --graph skeleton --edge-type none --out runs/skel_cross_b6` | pff | CROSS | thr 58.7 / all 69.1 |
| skel_cross_b8 | `python train.py --model b8 --protocol pff --label CROSS --graph skeleton --out runs/skel_cross_b8` | pff | CROSS | thr 57.4 / all 62.2 |
| skel_free_kick_b3 | `python train.py --model b3 --protocol pff --label FREE KICK --graph skeleton --edge-type skeleton --out runs/skel_free_kick_b3` | pff | FREE KICK | thr 31.3 / all 37.1 |
| skel_free_kick_b4 | `python train.py --model b4 --protocol pff --label FREE KICK --graph skeleton --edge-type skeleton --out runs/skel_free_kick_b4` | pff | FREE KICK | thr 18.0 / all 34.0 |
| skel_free_kick_b5 | `python train.py --model b5 --protocol pff --label FREE KICK --graph skeleton --edge-type skeleton --out runs/skel_free_kick_b5` | pff | FREE KICK | thr 23.9 / all 32.3 |
| skel_free_kick_b6 | `python train.py --model b6 --protocol pff --label FREE KICK --graph skeleton --edge-type none --out runs/skel_free_kick_b6` | pff | FREE KICK | thr 26.1 / all 36.8 |
| skel_free_kick_b8 | `python train.py --model b8 --protocol pff --label FREE KICK --graph skeleton --out runs/skel_free_kick_b8` | pff | FREE KICK | thr 26.4 / all 36.4 |
| skel_goal_b3 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_goal_b4 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_goal_b5 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_goal_b6 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_header_b3 | `python train.py --model b3 --protocol pff --label HEADER --graph skeleton --edge-type skeleton --out runs/skel_header_b3` | pff | HEADER | thr 82.3 / all 86.1 |
| skel_header_b4 | `python train.py --model b4 --protocol pff --label HEADER --graph skeleton --edge-type skeleton --out runs/skel_header_b4` | pff | HEADER | thr 84.2 / all 90.4 |
| skel_header_b4_s1 | `python train.py --model b4 --protocol pff --label HEADER --graph skeleton --seed 1 --edge-type skeleton --out runs/skel_header_b4_s1` | pff | HEADER | thr 84.9 / all 88.5 |
| skel_header_b4_s2 | `python train.py --model b4 --protocol pff --label HEADER --graph skeleton --seed 2 --edge-type skeleton --out runs/skel_header_b4_s2` | pff | HEADER | thr 85.2 / all 89.8 |
| skel_header_b5 | `python train.py --model b5 --protocol pff --label HEADER --graph skeleton --edge-type skeleton --out runs/skel_header_b5` | pff | HEADER | thr 86.6 / all 90.8 |
| skel_header_b5_s1 | `python train.py --model b5 --protocol pff --label HEADER --graph skeleton --seed 1 --edge-type skeleton --out runs/skel_header_b5_s1` | pff | HEADER | thr 86.2 / all 91.4 |
| skel_header_b5_s2 | `python train.py --model b5 --protocol pff --label HEADER --graph skeleton --seed 2 --edge-type skeleton --out runs/skel_header_b5_s2` | pff | HEADER | thr 85.9 / all 90.7 |
| skel_header_b6 | `python train.py --model b6 --protocol pff --label HEADER --graph skeleton --edge-type none --out runs/skel_header_b6` | pff | HEADER | thr 84.9 / all 89.1 |
| skel_header_b8 | `python train.py --model b8 --protocol pff --label HEADER --graph skeleton --out runs/skel_header_b8` | pff | HEADER | thr 85.1 / all 90.0 |
| skel_header_b8_s1 | `python train.py --model b8 --protocol pff --label HEADER --graph skeleton --seed 1 --out runs/skel_header_b8_s1` | pff | HEADER | thr 82.4 / all 89.2 |
| skel_header_b8_s2 | `python train.py --model b8 --protocol pff --label HEADER --graph skeleton --seed 2 --out runs/skel_header_b8_s2` | pff | HEADER | thr 85.0 / all 89.8 |
| skel_high_pass_b3 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_high_pass_b4 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_high_pass_b5 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_high_pass_b6 | `(no summary: incomplete or smoke run)` |  |  |  |
| skel_out_b3 | `python train.py --model b3 --protocol pff --label OUT --graph skeleton --edge-type skeleton --out runs/skel_out_b3` | pff | OUT | thr 50.4 / all 62.6 |
| skel_out_b4 | `python train.py --model b4 --protocol pff --label OUT --graph skeleton --edge-type skeleton --out runs/skel_out_b4` | pff | OUT | thr 43.1 / all 56.9 |
| skel_out_b5 | `python train.py --model b5 --protocol pff --label OUT --graph skeleton --edge-type skeleton --out runs/skel_out_b5` | pff | OUT | thr 46.1 / all 57.9 |
| skel_out_b6 | `python train.py --model b6 --protocol pff --label OUT --graph skeleton --edge-type none --out runs/skel_out_b6` | pff | OUT | thr 48.8 / all 57.2 |
| skel_out_b8 | `python train.py --model b8 --protocol pff --label OUT --graph skeleton --out runs/skel_out_b8` | pff | OUT | thr 48.5 / all 59.5 |
| skel_pass_b3 | `python train.py --model b3 --protocol pff --label PASS --graph skeleton --edge-type skeleton --out runs/skel_pass_b3` | pff | PASS | thr 83.2 / all 85.8 |
| skel_pass_b4 | `python train.py --model b4 --protocol pff --label PASS --graph skeleton --edge-type skeleton --out runs/skel_pass_b4` | pff | PASS | thr 81.6 / all 85.1 |
| skel_pass_b5 | `python train.py --model b5 --protocol pff --label PASS --graph skeleton --edge-type skeleton --out runs/skel_pass_b5` | pff | PASS | thr 81.4 / all 85.5 |
| skel_pass_b6 | `python train.py --model b6 --protocol pff --label PASS --graph skeleton --edge-type none --out runs/skel_pass_b6` | pff | PASS | thr 81.7 / all 84.8 |
| skel_pass_b8 | `python train.py --model b8 --protocol pff --label PASS --graph skeleton --out runs/skel_pass_b8` | pff | PASS | thr 80.9 / all 85.2 |
| skel_player_successful_tackle_b3 | `python train.py --model b3 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skeleton --edge-type skeleton --out runs/skel_player_successful_tackle_b3` | pff | PLAYER SUCCESSFUL TACKLE | thr 40.2 / all 48.3 |
| skel_player_successful_tackle_b4 | `python train.py --model b4 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skeleton --edge-type skeleton --out runs/skel_player_successful_tackle_b4` | pff | PLAYER SUCCESSFUL TACKLE | thr 43.5 / all 53.9 |
| skel_player_successful_tackle_b5 | `python train.py --model b5 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skeleton --edge-type skeleton --out runs/skel_player_successful_tackle_b5` | pff | PLAYER SUCCESSFUL TACKLE | thr 42.7 / all 53.0 |
| skel_player_successful_tackle_b6 | `python train.py --model b6 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skeleton --edge-type none --out runs/skel_player_successful_tackle_b6` | pff | PLAYER SUCCESSFUL TACKLE | thr 43.3 / all 52.7 |
| skel_player_successful_tackle_b8 | `python train.py --model b8 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skeleton --out runs/skel_player_successful_tackle_b8` | pff | PLAYER SUCCESSFUL TACKLE | thr 47.3 / all 55.2 |
| skel_shot_b3 | `python train.py --model b3 --protocol pff --label SHOT --graph skeleton --edge-type skeleton --out runs/skel_shot_b3` | pff | SHOT | thr 49.5 / all 59.2 |
| skel_shot_b4 | `python train.py --model b4 --protocol pff --label SHOT --graph skeleton --edge-type skeleton --out runs/skel_shot_b4` | pff | SHOT | thr 60.3 / all 66.5 |
| skel_shot_b5 | `python train.py --model b5 --protocol pff --label SHOT --graph skeleton --edge-type skeleton --out runs/skel_shot_b5` | pff | SHOT | thr 53.2 / all 59.9 |
| skel_shot_b6 | `python train.py --model b6 --protocol pff --label SHOT --graph skeleton --edge-type none --out runs/skel_shot_b6` | pff | SHOT | thr 57.0 / all 64.1 |
| skel_shot_b8 | `python train.py --model b8 --protocol pff --label SHOT --graph skeleton --out runs/skel_shot_b8` | pff | SHOT | thr 48.5 / all 53.8 |
| skel_smoke | `python train.py --model b4 --protocol pff --label HEADER --graph skeleton --edge-type skeleton --out runs/skel_smoke` | pff | HEADER | thr 75.3 / all 83.9 |
| skel_throw_in_b3 | `python train.py --model b3 --protocol pff --label THROW IN --graph skeleton --edge-type skeleton --out runs/skel_throw_in_b3` | pff | THROW IN | thr 69.3 / all 78.2 |
| skel_throw_in_b4 | `python train.py --model b4 --protocol pff --label THROW IN --graph skeleton --edge-type skeleton --out runs/skel_throw_in_b4` | pff | THROW IN | thr 71.7 / all 78.6 |
| skel_throw_in_b5 | `python train.py --model b5 --protocol pff --label THROW IN --graph skeleton --edge-type skeleton --out runs/skel_throw_in_b5` | pff | THROW IN | thr 75.1 / all 77.1 |
| skel_throw_in_b6 | `python train.py --model b6 --protocol pff --label THROW IN --graph skeleton --edge-type none --out runs/skel_throw_in_b6` | pff | THROW IN | thr 70.2 / all 76.1 |
| skel_throw_in_b8 | `python train.py --model b8 --protocol pff --label THROW IN --graph skeleton --out runs/skel_throw_in_b8` | pff | THROW IN | thr 75.4 / all 79.9 |
| skelk_cross_b7 | `python train.py --model b7 --protocol pff --label CROSS --graph skelk --out runs/skelk_cross_b7` | pff | CROSS | thr 51.0 / all 62.7 |
| skelk_free_kick_b7 | `python train.py --model b7 --protocol pff --label FREE KICK --graph skelk --out runs/skelk_free_kick_b7` | pff | FREE KICK | thr 27.8 / all 31.5 |
| skelk_header_b7 | `python train.py --model b7 --protocol pff --label HEADER --graph skelk --out runs/skelk_header_b7` | pff | HEADER | thr 82.9 / all 87.3 |
| skelk_out_b7 | `python train.py --model b7 --protocol pff --label OUT --graph skelk --out runs/skelk_out_b7` | pff | OUT | thr 45.6 / all 61.1 |
| skelk_pass_b7 | `python train.py --model b7 --protocol pff --label PASS --graph skelk --out runs/skelk_pass_b7` | pff | PASS | thr 78.7 / all 84.7 |
| skelk_player_successful_tackle_b7 | `python train.py --model b7 --protocol pff --label PLAYER SUCCESSFUL TACKLE --graph skelk --out runs/skelk_player_successful_tackle_b7` | pff | PLAYER SUCCESSFUL TACKLE | thr 43.3 / all 55.2 |
| skelk_shot_b7 | `python train.py --model b7 --protocol pff --label SHOT --graph skelk --out runs/skelk_shot_b7` | pff | SHOT | thr 54.6 / all 59.8 |
| skelk_throw_in_b7 | `python train.py --model b7 --protocol pff --label THROW IN --graph skelk --out runs/skelk_throw_in_b7` | pff | THROW IN | thr 75.1 / all 79.9 |
