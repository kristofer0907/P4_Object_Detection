#!/bin/sh
### End-to-end pipeline: Part 4.1 -> Part 4.2 -> Part 4.3 in one GPU job
### Alternative queues on DTU HPC: gpua100, gpua40, gpul40s
#BSUB -q gpuv100
#BSUB -J pothole_all
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 03:00
#BSUB -o logs/all_%J.out
#BSUB -e logs/all_%J.err

set -euo pipefail
mkdir -p logs

module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
unset PYTHONPATH
source .venv/bin/activate

nvidia-smi

echo "=== Running Part 4.1: Object Proposals ==="
python -m src.run_part41 \
    --data-dir /dtu/datasets1/02516/potholes \
    --results-dir results \
    --ss-mode fast \
    --ss-max-dim 500 \
    --max-proposals 2000 \
    --num-proposals 1000 \
    --pos-iou-thresh 0.5 \
    --neg-iou-high 0.3 \
    --num-workers 4

echo "=== Running Part 4.2: Object Detector Training ==="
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

echo "=== Running Part 4.3: Testing, NMS, and AP Evaluation ==="
python -m src.run_part43 \
    --results-dir results \
    --batch-size 128 \
    --nms-iou-thresh 0.3 \
    --ap-score-thresh 0.05 \
    --vis-score-thresh 0.5 \
    --eval-iou-thresh 0.5 \
    --num-workers 4

echo "=== All parts finished successfully ==="
