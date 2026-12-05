#!/usr/bin/env bash
# One-time environment setup on DTU HPC (run on a login node from project root).
set -euo pipefail

mkdir -p logs results

# Load a recent Python 3 module available on DTU HPC
module purge || true
module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
unset PYTHONPATH

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt

# Verify OpenCV Selective Search and PyTorch installation
python -c "import cv2, torch, torchvision; assert hasattr(cv2, 'ximgproc'), 'Missing opencv-contrib-python'; print('OK:', cv2.__version__, 'torch:', torch.__version__, 'cuda_built:', torch.version.cuda)"

echo "Environment ready. Submit jobs with: bsub < hpc/job_all.sh"
