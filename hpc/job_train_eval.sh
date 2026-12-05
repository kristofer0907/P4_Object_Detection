#!/bin/sh
### Part 4.2 (training + val eval) -> Part 4.3 (test inference, NMS, AP)
### Uses precomputed proposals.pkl and labels.pkl from Part 4.1 directly.
### Override queue at submit time if needed: bsub -q gpua10 < hpc/job_train_eval.sh
#BSUB -q c02516
#BSUB -J pothole_train_eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 02:00
#BSUB -o logs/train_eval_%J.out
#BSUB -e logs/train_eval_%J.err

set -euo pipefail
mkdir -p logs results

module load python3/3.11.9 2>/dev/null || module load python3/3.11.7 2>/dev/null || module load python3
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
unset PYTHONPATH
source .venv/bin/activate

nvidia-smi

echo "=== Running Part 4.2: Train & Validate Proposal Classifier CNN ==="
python train.py \
    --labels-path labels.pkl \
    --data-dir /dtu/datasets1/02516/potholes \
    --output-dir results/part42 \
    --backbone resnet18 \
    --context-pad 16 \
    --sampling balanced \
    --pos-fraction 0.25 \
    --batch-size 64 \
    --epochs 15 \
    --freeze-epochs 2 \
    --lr-head 1e-3 \
    --lr-backbone 1e-4 \
    --num-workers 4

echo "=== Running Part 4.3: Test Inference, NMS, and AP Evaluation ==="
python evaluate.py \
    --proposals-path proposals.pkl \
    --checkpoint results/part42/best_detector.pt \
    --data-dir /dtu/datasets1/02516/potholes \
    --output-dir results/part43 \
    --num-proposals 1000 \
    --batch-size 128 \
    --nms-iou-thresh 0.3 \
    --ap-score-thresh 0.05 \
    --vis-score-thresh 0.5 \
    --eval-iou-thresh 0.5 \
    --num-workers 4

echo "=== Part 4.2 + 4.3 finished successfully ==="
