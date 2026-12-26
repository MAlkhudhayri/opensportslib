#!/bin/bash
# Environment for the FDP video baseline on a DGX Spark (aarch64, GB10, CUDA 13).
set -eo pipefail
cd "$(dirname "$0")/.."
# Use a CPython that has CUDA-enabled aarch64 torch wheels (3.10 to 3.13); Miniconda's 3.14 does not yet.
PYBIN=""
for c in python3.12 python3.11 python3.13 python3.10 /usr/bin/python3; do
  if command -v $c >/dev/null 2>&1; then v=$($c -c 'import sys; print(sys.version_info.minor)'); if [ "$v" -ge 10 ] && [ "$v" -le 13 ]; then PYBIN=$(command -v $c); break; fi; fi
done
[ -n "$PYBIN" ] || { echo "no CPython 3.10-3.13 found; install python3.12 and python3.12-venv"; exit 1; }
echo "using $PYBIN ($($PYBIN --version))"
$PYBIN -m venv venv
source venv/bin/activate
pip install --upgrade pip
# CUDA 13 aarch64 build of torch; falls back to the default index if the cu130 index has no wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 || pip install torch torchvision
pip install opencv-python-headless timm tabulate omegaconf wandb tqdm numpy pandas scipy scikit-learn matplotlib pyyaml h5py huggingface_hub
pip install -e ./opensportslib
python - <<'PY'
import torch, cv2, timm, opensportslib
print("torch", torch.__version__, "cuda available", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
      "| cv2", cv2.__version__, "| timm", timm.__version__)
PY
