# Project 4 — Pothole Object Detection (DTU 02516 IDLCV)

R-CNN-style object detection pipeline on the DTU Potholes dataset (`/dtu/datasets1/02516/potholes/`).

## Pipeline Overview

| Part | Files | Outputs |
|---|---|---|
| **4.1 — Proposals & Labeling** | `utils.py`, `plot_gt.py`, `proposals.py`, `proposal_recall.py`, `quality_test.py`, `label_proposals.py` | `gt_examples.png`, `proposal_recall.png`, `proposals.pkl`, `labels.pkl` |
| **4.2 — Proposal Classifier CNN** | `dataset.py`, `model.py`, `train.py` | `results/part42/best_detector.pt`, `part42_summary.json`, `training_curves.png`, `val_confusion_matrix.png` |
| **4.3 — Testing, NMS & AP** | `nms.py`, `evaluate.py` | `results/part43/part43_summary.json`, `pr_curve.png`, `nms_ablation.png`, `nms_comparison.png`, `test_detections.png` |

## Running on DTU HPC

`proposals.pkl` (665 images) and `labels.pkl` (478 train / 120 val) are already precomputed in this repository, so Part 4.2 + 4.3 can be run directly:

```bash
# 1. One-time environment setup (on login node)
bash hpc/setup_env.sh

# 2. Submit Part 4.2 + 4.3 GPU job (defaults to course queue c02516)
mkdir -p logs
bsub < hpc/job_train_eval.sh
```

To regenerate Part 4.1 proposals from scratch as well:
```bash
bsub < hpc/job_all.sh
```

## Useful Ablations (for the 3-page report)

- **Context padding ablation** (`0px` tight crop vs. `16px` R-CNN context pad):
  ```bash
  python train.py --context-pad 0 --output-dir results/part42_nopad
  python evaluate.py --checkpoint results/part42_nopad/best_detector.pt --output-dir results/part43_nopad
  ```
- **Class imbalance ablation** (`balanced` vs. `uniform` or `weighted_loss`):
  ```bash
  python train.py --sampling uniform --output-dir results/part42_uniform
  ```
- **Instant NMS / visualization re-evaluation** (reuses cached CNN scores):
  ```bash
  python evaluate.py --reuse-raw-scores --nms-iou-thresh 0.25 --vis-score-thresh 0.6
  ```

## Local Verification

```bash
python tests/test_pipeline.py
```
