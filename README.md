# Project 4 — Detecting Potholes in the Wild (DTU 02516 IDLCV)

End-to-end R-CNN-style object detection pipeline covering all three parts of Project 4 on the DTU Potholes dataset (`/dtu/datasets1/02516/potholes/`):

- **Part 4.1 — Object Proposals** (`src/run_part41.py`, `src/proposals.py`)
  - Parses PascalVOC XML annotations + `splits.json`, splits `train` deterministically into `train`/`val` (80/20, `seed=42`), and saves GT visualization (`results/part41/gt_examples.png`).
  - Extracts Selective Search proposals (`cv2.ximgproc.segmentation`) with aspect-ratio-preserving downscaling (`--ss-max-dim 500`) and rescaling back to original pixel coordinates.
  - Evaluates **Recall@0.50**, **Recall@0.70**, and **MABO** on the training set as a function of proposal count $K \in [50, 2000]$ (`results/part41/proposal_recall_vs_k.png`).
  - Assigns R-CNN labels (`IoU >= 0.5` → pothole `1`; `IoU < 0.3` → background `0`; `[0.3, 0.5)` → ignored `-1`, plus GT boxes added to train only) and caches compressed `.npz` proposals for fast loading in 4.2 and 4.3.

- **Part 4.2 — Object Detector CNN** (`src/run_part42.py`, `src/detector_dataset.py`, `src/model.py`, `src/train_detector.py`)
  - Pretrained CNN classifier (`resnet18` default; also supports `resnet50`, `mobilenet_v3_small`, `vgg16`) with $N+1 = 2$ output classes (`background`, `pothole`).
  - Crops proposals with R-CNN context padding (`16px` in `224x224` warped space) and handles severe background/foreground imbalance via `BalancedBatchSampler` (25% positive / 75% negative per minibatch, matching Girshick et al., 2014). Also supports `--sampling weighted_loss` and `--sampling uniform` for ablations.
  - Fine-tunes with head-only warmup (`--freeze-epochs 2`) followed by full fine-tuning with differential learning rates (`lr_backbone=1e-4`, `lr_head=1e-3`, AdamW + cosine decay + AMP).
  - Evaluates proposal classification on the full (naturally imbalanced) validation set, reporting overall accuracy, balanced accuracy, per-class recall, precision, F1, ROC-AUC, PR-AUC, training curves (`results/part42/training_curves.png`), and confusion matrix (`results/part42/val_confusion_matrix.png`).

- **Part 4.3 — Testing, NMS, and AP Evaluation** (`src/run_part43.py`, `src/nms.py`, `src/evaluate_ap.py`)
  - Runs batched CNN inference across top-$K$ proposals on all test images and caches raw scores (`results/part43/test_raw_predictions.npz`).
  - Applies a **from-scratch** greedy Non-Maximum Suppression implementation (`src/nms.py`) and compares detection performance before vs. after NMS (`results/part43/nms_comparison.png`).
  - Computes **from-scratch** Pascal VOC all-point AP@0.50, VOC 11-point AP@0.50, AP@0.75, and COCO-style AP@[0.50:0.95] (`src/evaluate_ap.py`), runs an NMS IoU threshold sensitivity sweep (`results/part43/nms_ablation.png`), and saves the Precision-Recall curve (`results/part43/pr_curve.png`) and qualitative TP/FP/GT detections (`results/part43/test_detections.png`).

---

## Project Structure

```
idlcv-project4-potholes/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py              # Shared default hyperparameters and paths
│   ├── dataset_utils.py       # PascalVOC XML + splits.json loader, IoU, GT visualization
│   ├── proposals.py           # Part 4.1: Selective Search, Recall/MABO eval, labeling, .npz cache
│   ├── detector_dataset.py    # Part 4.2: Context-padded crop Dataset + BalancedBatchSampler
│   ├── model.py               # Part 4.2: Pretrained CNN classifier (N+1 classes)
│   ├── train_detector.py      # Part 4.2: Train/val loops, metrics, curves, confusion matrix
│   ├── nms.py                 # Part 4.3: From-scratch Non-Maximum Suppression
│   ├── evaluate_ap.py         # Part 4.3: From-scratch Pascal VOC AP + PR & detection plots
│   ├── run_part41.py          # CLI entrypoint for Part 4.1
│   ├── run_part42.py          # CLI entrypoint for Part 4.2
│   └── run_part43.py          # CLI entrypoint for Part 4.3
├── hpc/
│   ├── setup_env.sh           # One-time venv setup on DTU HPC
│   ├── job_part41_proposals.sh
│   ├── job_part42_train.sh
│   ├── job_part43_eval.sh
│   └── job_all.sh             # Full 4.1 -> 4.2 -> 4.3 pipeline in one GPU job
└── tests/
    └── smoke_test.py          # Synthetic end-to-end + unit tests (IoU, NMS, AP)
```

---

## Running on DTU HPC

### 1. Copy the project to DTU HPC

```bash
rsync -avz --exclude '.venv' --exclude 'results' --exclude 'logs' --exclude '__pycache__' \
    /home/apros/Projects/idlcv-project4-potholes/ <your_dtu_user>@login2.hpc.dtu.dk:~/idlcv-project4-potholes/
```

### 2. Set up the Python environment (once, on the login node)

```bash
ssh <your_dtu_user>@login2.hpc.dtu.dk
cd ~/idlcv-project4-potholes
bash hpc/setup_env.sh
```

### 3. Submit jobs

Run the entire pipeline sequentially in a single GPU job:

```bash
bsub < hpc/job_all.sh
```

Or run each part separately (useful for iterating on Part 4.2/4.3 without re-running Selective Search):

```bash
bsub < hpc/job_part41_proposals.sh   # CPU job (~1-2 min)
bsub < hpc/job_part42_train.sh       # GPU job (~10-20 min)
bsub < hpc/job_part43_eval.sh        # GPU job (~2-5 min)
```

Monitor jobs with `bstat` / `bjobs` and inspect logs in `logs/`.

### 4. Fast re-evaluation / ablations

- Re-run Part 4.3 NMS/AP plots with a different threshold without re-running CNN inference:
  ```bash
  python -m src.run_part43 --results-dir results --reuse-raw-scores --nms-iou-thresh 0.25 --vis-score-thresh 0.6
  ```
- Compare imbalanced vs. balanced training (great ablation for the 3-page report):
  ```bash
  python -m src.run_part42 --results-dir results --sampling uniform --epochs 10
  ```

---

## Generated Outputs for the 3-Page Report

| Part | Metrics JSON | Figures |
|---|---|---|
| **4.1** | `results/part41/part41_summary.json` | `gt_examples.png`, `proposal_recall_vs_k.png`, `labeled_proposals_examples.png` |
| **4.2** | `results/part42/part42_summary.json` | `training_curves.png`, `val_confusion_matrix.png` |
| **4.3** | `results/part43/part43_summary.json` | `pr_curve.png`, `nms_ablation.png`, `nms_comparison.png`, `test_detections.png` |

---

## Local Verification (Synthetic Smoke Test)

Verify the entire pipeline (4.1 → 4.2 → 4.3) plus exact unit tests for IoU, NMS, and AP on a synthetic PascalVOC dataset without needing the DTU dataset:

```bash
python tests/smoke_test.py
```
