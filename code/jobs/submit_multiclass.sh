#!/bin/bash
# Joint multi-class training (all 8 PFF classes, one head each) and the
# two-level B9 model. Run from the repo root. Each line is one GPU job.
set -e
cd /home/alkhudmk/ai4sports_semester2
GPU=(--constraint="v100|a100")   # 32/80 GB cards; older cards hold 11-16 GB
sub() { name=$1; shift; sbatch -J "$name" "${GPU[@]}" "$@" jobs/train.sh --protocol pff --label ALL --out "runs/$name" --val-every 1000 "${EXTRA[@]}" | sed "s/^/$name: /"; }
# --- set B: the baselines trained on all classes, tested per class (headers included)
EXTRA=(--model b1 --graph field);                    sub all_field_b1
EXTRA=(--model b2 --graph field);                    sub all_field_b2
EXTRA=(--model b3 --graph field --edge-type none);   sub all_field_b3
EXTRA=(--model b4 --graph field);                    sub all_field_b4
EXTRA=(--model b5 --graph field);                    sub all_field_b5
EXTRA=(--model b6 --graph field);                    sub all_field_b6
EXTRA=(--model b8 --graph field);                    sub all_field_b8
EXTRA=(--model b4 --graph skeleton --edge-type skeleton); sub all_skel_b4
EXTRA=(--model b5 --graph skeleton);                 sub all_skel_b5
EXTRA=(--model b6 --graph skeleton);                 sub all_skel_b6
EXTRA=(--model b8 --graph skeleton);                 sub all_skel_b8
EXTRA=(--model b7 --graph skelk);                    sub all_skelk_b7
# --- set A: two-level frame Hyper-GCN + skeleton CTR-GCN (B9)
HIER=(--mem=118G)   # Ibex caps memory at 120 GB per A100; the hier layout needs ~80 GB
EXTRA=(--model b9 --graph hier --seed 0);            sub all_hier_b9_s0 "${HIER[@]}"
EXTRA=(--model b9 --graph hier --seed 1);            sub all_hier_b9_s1 "${HIER[@]}"
EXTRA=(--model b9 --graph hier --no-frame);          sub all_hier_b9_noframe "${HIER[@]}"
