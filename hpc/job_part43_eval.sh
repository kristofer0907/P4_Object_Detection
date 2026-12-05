#!/bin/sh
### Part 4.3: Test-set inference, NMS, and Average Precision evaluation (GPU)
#BSUB -q gpuv100
#BSUB -J pothole_p43
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -o logs/part43_%J.out
#BSUB -e logs/part43_%J.err

set -euo pipefail
mkdir -p logs

module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
unset PYTHONPATH
source .venv/bin/activate

nvidia-smi

python -m src.run_part43 \
    --results-dir results \
    --batch-size 128 \
    --nms-iou-thresh 0.3 \
    --ap-score-thresh 0.05 \
    --vis-score-thresh 0.5 \
    --eval-iou-thresh 0.5 \
    --num-workers 4
