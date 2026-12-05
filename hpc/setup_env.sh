#!/usr/bin/env bash
# One-time virtual environment setup on DTU HPC (run on login node from repo root).
set -euo pipefail

mkdir -p logs results

module purge || true
module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
unset PYTHONPATH

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt

python -c "import cv2, pandas, sklearn, torch, torchvision; assert hasattr(cv2, 'ximgproc'), 'Missing opencv-contrib-python'; print('OK:', cv2.__version__, 'torch:', torch.__version__, 'cuda:', torch.version.cuda)"

echo "Environment ready. Submit Part 4.2 + 4.3 job with: bsub < hpc/job_train_eval.sh"
