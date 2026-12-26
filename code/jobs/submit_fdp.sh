#!/bin/bash
# Joint multi-class training on the FIFA FDP-2022 labels (14 classes), same
# models and split as jobs/submit_multiclass.sh. Run from the repo root.
set -e
cd /home/alkhudmk/ai4sports_semester2
GPU=(--constraint="v100|a100")
sub() { name=$1; shift; sbatch -J "$name" "${GPU[@]}" "$@" jobs/train.sh --protocol pff --source fdp --label ALL --out "runs/$name" --val-every 1000 "${EXTRA[@]}" | sed "s/^/$name: /"; }
EXTRA=(--model b2 --graph field);                          sub fdp_field_b2
EXTRA=(--model b4 --graph field);                          sub fdp_field_b4
EXTRA=(--model b5 --graph field);                          sub fdp_field_b5
EXTRA=(--model b8 --graph field);                          sub fdp_field_b8
EXTRA=(--model b4 --graph skeleton --edge-type skeleton);  sub fdp_skel_b4
EXTRA=(--model b5 --graph skeleton);                       sub fdp_skel_b5
EXTRA=(--model b7 --graph skelk);                          sub fdp_skelk_b7
EXTRA=(--model b9 --graph hier --seed 0);                  sub fdp_hier_b9_s0 --mem=118G
