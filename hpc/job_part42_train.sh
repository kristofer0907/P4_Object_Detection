#!/bin/sh
### Part 4.2: Fine-tune R-CNN proposal classifier CNN (GPU)
#BSUB -q gpuv100
#BSUB -J pothole_p42
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 02:00
#BSUB -o logs/part42_%J.out
#BSUB -e logs/part42_%J.err

set -euo pipefail
mkdir -p logs

module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
unset PYTHONPATH
source .venv/bin/activate

nvidia-smi

python -m src.run_part42 \
    --results-dir results \
    --backbone resnet18 \
    --sampling balanced \
    --pos-fraction 0.25 \
    --batch-size 64 \
    --max-batches-per-epoch 600 \
    --epochs 15 \
    --freeze-epochs 2 \
    --lr-head 1e-3 \
    --lr-backbone 1e-4 \
    --num-workers 4
