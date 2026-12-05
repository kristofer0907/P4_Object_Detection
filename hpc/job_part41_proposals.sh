#!/bin/sh
### Part 4.1: Selective Search proposal extraction, evaluation, and labeling (CPU)
#BSUB -q hpc
#BSUB -J pothole_p41
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 01:00
#BSUB -o logs/part41_%J.out
#BSUB -e logs/part41_%J.err

set -euo pipefail
mkdir -p logs

module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
unset PYTHONPATH
source .venv/bin/activate

python -m src.run_part41 \
    --data-dir /dtu/datasets1/02516/potholes \
    --results-dir results \
    --ss-mode fast \
    --ss-max-dim 500 \
    --max-proposals 2000 \
    --num-proposals 1000 \
    --pos-iou-thresh 0.5 \
    --neg-iou-high 0.3 \
    --num-workers 8
