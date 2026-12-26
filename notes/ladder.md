# Header spotting: B0-B4 ladder

Test game 128083 (2022 final), 105 in-play human-labelled headers. Scored with
`GroundTruth` + `evaluate` from opensportslib's `scripts/run_h5_header_rule_inference.py`.
Recall and precision are at the run's own confidence threshold.

### Main protocol: train 56 games (skeleton_recall pseudo-labels), test the final (human labels)

| Method | Seeds | Tight avg mAP | mAP@1s | Recall@1s | Prec@1s | #pred | Params | Train (min) |
|---|---|---|---|---|---|---|---|---|
| B0 skeleton_max_recall+b1score | 1 | **81.7** | 81.9 | 100.0 | 61.4 | 171 | — | — |
| B0 skeleton_recall+b1score | 1 | **81.1** | 81.0 | 97.1 | 69.4 | 147 | — | — |
| B3 per-frame GNN + GRU | 3 | **80.2** ± 1.6 | 79.5 | 93.0 | 68.8 | 143 | 159k | 97 |
| B4 spatiotemporal GNN | 3 | **79.4** ± 2.1 | 80.1 | 99.7 | 61.1 | 173 | 234k | 167 |
| B2 1D temporal conv (flattened) | 3 | **76.6** ± 2.1 | 75.5 | 97.5 | 63.5 | 162 | 914k | 12 |
| B1 MLP (per-frame, flattened) | 3 | **76.6** ± 1.4 | 74.8 | 91.4 | 58.1 | 166 | 380k | 7 |
| B0 skeleton+b1score | 1 | **74.0** | 74.0 | 91.4 | 86.5 | 111 | — | — |
| B0 skeleton_recall | 1 | **69.2** | 67.1 | 97.1 | 69.4 | 147 | — | — |
| B0 skeleton | 1 | **69.2** | 70.1 | 91.4 | 86.5 | 111 | — | — |
| B0 skeleton_max_recall | 1 | **66.2** | 65.3 | 100.0 | 61.4 | 171 | — | — |
| B0 distance | 1 | **59.4** | 55.3 | 95.2 | 70.4 | 142 | — | — |
| B0 distance_angle | 1 | **59.0** | 57.1 | 92.4 | 72.4 | 134 | — | — |
| B0 distance_speed_angle | 1 | **25.7** | 23.5 | 46.7 | 56.3 | 87 | — | — |
| B0 distance_speed | 1 | **25.1** | 23.5 | 46.7 | 55.7 | 88 | — | — |

### Graph ablation (seed 0, main protocol)

| Method | Seeds | Tight avg mAP | mAP@1s | Recall@1s | Prec@1s | #pred | Params | Train (min) |
|---|---|---|---|---|---|---|---|---|
| B3 edges=none | 3 | **82.1** ± 0.6 | 82.1 | 98.4 | 61.1 | 170 | 159k | 49 |
| B4 edges=distance | 1 | **81.8** | 81.8 | 99.0 | 61.2 | 170 | 234k | 135 |
| B3 conv=gin | 1 | **81.7** | 80.9 | 96.2 | 63.1 | 160 | 161k | 97 |
| B3 edges=ball_knn | 3 | **81.2** ± 1.6 | 81.4 | 97.8 | 61.9 | 166 | 159k | 58 |
| B3 edges=knn | 1 | **80.8** | 79.1 | 89.5 | 72.9 | 129 | 159k | 105 |
| B4 edges=ball_knn | 1 | **80.0** | 80.5 | 99.0 | 68.9 | 151 | 234k | 139 |
| B3 conv=gen | 1 | **79.9** | 80.0 | 97.1 | 68.9 | 148 | 193k | 546 |
| B3 edges=full | 2 | **79.7** ± 2.0 | 79.0 | 93.8 | 64.0 | 154 | 159k | 141 |
| B3 edges=distance | 1 | **79.6** | 78.4 | 95.2 | 64.1 | 156 | 159k | 59 |
| B4 edges=none | 1 | **78.9** | 79.5 | 99.0 | 61.5 | 169 | 234k | 147 |
| B4 edges=knn | 1 | **78.8** | 79.1 | 99.0 | 63.0 | 165 | 234k | 139 |
| B3 conv=gat | 1 | **78.6** | 78.4 | 98.1 | 59.9 | 172 | 160k | 367 |
| B3 edges=ball_distance | 1 | **78.4** | 79.7 | 96.2 | 70.6 | 143 | 159k | 55 |
| B3 conv=sageconv | 1 | **78.3** | 78.5 | 100.0 | 62.5 | 168 | 209k | 572 |

### Human-only protocol: train final period 1 (48 headers), test period 2 (57 headers)

| Method | Seeds | Tight avg mAP | mAP@1s | Recall@1s | Prec@1s | #pred | Params | Train (min) |
|---|---|---|---|---|---|---|---|---|
| B0 skeleton_recall | 1 | **72.3** | 69.7 | 96.5 | 72.4 | 76 | — | — |
| B0 skeleton | 1 | **71.3** | 71.8 | 91.2 | 86.7 | 60 | — | — |
| B0 skeleton_max_recall | 1 | **70.6** | 67.2 | 100.0 | 63.3 | 90 | — | — |
| B0 distance | 1 | **63.8** | 57.2 | 96.5 | 75.3 | 73 | — | — |
| B2 1D temporal conv (flattened) | 3 | **63.0** ± 2.0 | 59.6 | 68.4 | 67.5 | 58 | 914k | 6 |
| B0 distance_angle | 1 | **60.7** | 59.0 | 93.0 | 76.8 | 69 | — | — |
| B4 spatiotemporal GNN | 3 | **57.8** ± 1.8 | 54.7 | 72.5 | 66.0 | 63 | 234k | 76 |
| B3 per-frame GNN + GRU | 3 | **50.7** ± 7.8 | 48.0 | 51.5 | 66.0 | 45 | 159k | 42 |
| B1 MLP (per-frame, flattened) | 3 | **47.7** ± 1.7 | 44.5 | 54.4 | 54.4 | 57 | 380k | 3 |
| B0 distance_speed_angle | 1 | **28.4** | 25.6 | 50.9 | 64.4 | 45 | — | — |
| B0 distance_speed | 1 | **27.8** | 25.3 | 50.9 | 64.4 | 45 | — | — |
