#!/bin/bash
# Rewrite the absolute paths hard-coded in the scripts to your own locations.
# Usage: bash code/relocate.sh <package_root> <data_root> <scratch_root> <python>
#   package_root : where this package is unpacked (replaces /home/alkhudmk/ai4sports_semester2)
#   data_root    : where features/, skel/, skel_k4/, <game>/live_*.h5 and the annotation dirs live
#                  (replaces /ibex/user/alkhudmk/fwc2022)
#   scratch_root : where the 224p videos and video annotations live (replaces /ibex/scratch/alkhudmk/fdp_video)
#   python       : python executable with the environment of env/osl_gpu_pip_freeze.txt
set -e
PKG=$1; DATA=$2; SCR=$3; PY=$4
cd "$(dirname "$0")"
FILES=$(grep -rlE "/(ibex|home)/" headers/*.py jobs/*.sh headers/configs/*.yaml)
sed -i \
  -e "s#/home/alkhudmk/ai4sports_semester2/headers#$PKG/code/headers#g" \
  -e "s#/home/alkhudmk/ai4sports_semester2/opensportslib#$PKG/opensportslib#g" \
  -e "s#/home/alkhudmk/ai4sports_semester2/outputs#$PKG/results/outputs#g" \
  -e "s#/home/alkhudmk/ai4sports_semester2/logs#$PKG/logs#g" \
  -e "s#/home/alkhudmk/ai4sports_semester2/pixels_vs_positions/headers_data/FWC2022-final-224p-Milli-OpenSportsLib.json#$PKG/labels/FWC2022-final-224p-Milli-OpenSportsLib.json#g" \
  -e "s#/home/alkhudmk/ai4sports_semester2#$PKG#g" \
  -e "s#/ibex/user/alkhudmk/sngar-frames#$PKG/labels/sngar_frames_annotations#g" \
  -e "s#/ibex/user/alkhudmk/fdp2022/hf/gar10.json#$PKG/labels/gar10.json#g" \
  -e "s#/ibex/user/alkhudmk/fdp2022/events_all.pkl#$PKG/labels/events_all.pkl#g" \
  -e "s#/ibex/user/alkhudmk/fwc2022/release#$PKG/labels/release#g" \
  -e "s#/ibex/user/alkhudmk/fwc2022/headers_annotations.json#$PKG/labels/headers_annotations.json#g" \
  -e "s#/ibex/user/alkhudmk/fwc2022#$DATA#g" \
  -e "s#/ibex/scratch/alkhudmk/fdp_video#$SCR#g" \
  -e "s#/ibex/user/alkhudmk/fdp_video_runs#$SCR/runs#g" \
  -e "s#/ibex/user/alkhudmk/envs/osl_gpu/bin/python#$PY#g" \
  -e "s#/ibex/user/alkhudmk/envs/osl/bin/python#$PY#g" \
  -e "s#/ibex/user/alkhudmk/envs/osl/bin/hf#$(dirname $PY)/hf#g" \
  -e "s#/ibex/user/alkhudmk/envs/osl/bin#$(dirname $PY)#g" \
  $FILES
echo "rewrote: $FILES"
grep -rnE "/(ibex|home)/alkhudmk" headers/*.py jobs/*.sh headers/configs/*.yaml && echo "WARNING: paths above were not rewritten" || echo "no alkhudmk paths left"
