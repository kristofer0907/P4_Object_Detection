# Project 4 Results — Integrated Pipeline (PR #2 / `d833dcd`) & Comparison

End-to-end run of `train.py` (Part 4.2) and `evaluate.py` (Part 4.3) using the precomputed `proposals.pkl` and `labels.pkl` from the integrated `main` + PR #1 + PR #2 codebase (`d833dcd` / `9b6d8bc`), evaluated on the identical 67-image test split (`179` GT potholes, `seed=42`).

---

## Side-by-Side Comparison: Previous Pipeline vs. Integrated PR #2 Pipeline

| Metric | Previous Pipeline (`src/`, `699e6f1`) | Integrated PR #2 (`d833dcd`) | Delta (New − Old) |
|---|---:|---:|---:|
| **Train proposals (pos / neg)** | 10,700 / 285,452 (26.7:1) | 10,245 / 327,214 (31.9:1) | −455 pos / +41,762 neg |
| **Val proposals (pos / neg)** | 2,475 / 68,617 (27.7:1) | 2,436 / 78,746 (32.3:1) | −39 pos / +10,129 neg |
| **Best Epoch** | 13 / 15 | 13 / 15 | 0 |
| **Val Overall Accuracy** | 98.57% | **98.80%** | +0.23 pp |
| **Val Background Accuracy** | 99.26% | **99.49%** | +0.23 pp |
| **Val Pothole Precision** | 79.47% | **82.31%** | +2.84 pp |
| **Val Pothole Recall** | **79.27%** | 76.40% | −2.87 pp |
| **Val Balanced Accuracy** | **89.27%** | 87.94% | −1.33 pp |
| **Val Pothole F1** | **0.7937** | 0.7924 | −0.0013 |
| **Val ROC-AUC / PR-AUC** | **0.9867 / 0.8665** | 0.9829 / 0.8584 | −0.0038 / −0.0081 |
| **Test AP@0.50 (Before NMS)** | 0.1057 | **0.1197** | +0.0140 |
| **Test AP@0.50 (After NMS `0.30`)** | **0.5117** | 0.4990 | −0.0127 (−1.27 pp) |
| **Test AP@0.50 (11-pt, After NMS)** | **0.5073** | 0.4836 | −0.0237 |
| **Test Max Recall (After NMS `0.30`)** | **64.80%** (116 / 179 TP) | 59.22% (106 / 179 TP) | −5.58 pp (−10 TP) |
| **Test AP@0.75 (After NMS)** | **0.0846** | 0.0647 | −0.0199 |
| **Test AP@[.50:.95] (After NMS)** | **0.1883** | 0.1766 | −0.0117 |

### Key Takeaways from the Comparison

1. **Highly reproducible overall performance:** Both implementations converge at **epoch 13**, hit **`Val F1 ≈ 0.793`**, peak at **`NMS IoU = 0.30`**, and achieve **`AP@0.50 ≈ 0.50–0.51`** on the 67-image test set.
2. **Why the previous pipeline scored +1.27 pp higher AP@0.50 (`0.5117` vs `0.4990`):**
   - `proposals.py` in `main` keeps the raw first `2000` Selective Search boxes **without** minimum-size filtering (`min_box_size=10`) or deduplication, and upscales images whose longest side is `< 500 px` to `500 px`.
   - When `label_proposals.py` and `evaluate.py` slice the top `K = 1000` boxes, tiny/duplicate background boxes consume part of the 1,000-box budget—yielding **+41.8k more negative proposals** on train (`31.9:1` vs `26.7:1`), **−455 fewer positive training proposals**, and a drop in test-set pre-NMS recall (`67.60%` → `64.80%`) and post-NMS max recall (`64.80%` → `59.22%`).
   - Adding tiny-box filtering (`w >= 10, h >= 10`) + box deduplication to `proposals.py` would recover that ~1–2 pp AP gain while keeping `main`'s clean structure.

---

## Part 4.2 — Proposal Classifier Validation (`train.py`)

- **Config:** `resnet18` (ImageNet pretrained), `context_pad=16`, `sampling=balanced` (`pos_fraction=0.25`, `add_gt=True`), `batch_size=64` (`641` batches/epoch), `15` epochs (`2` frozen + `13` full fine-tune), `lr_head=1e-3`, `lr_backbone=1e-4`, AMP on RTX 5090.
- **Best Validation Metrics (Epoch 13):**
  - Overall Accuracy: **`98.80%`** | Balanced Accuracy: **`87.94%`**
  - Background Accuracy: **`99.49%`** (TN=78,346, FP=400)
  - Pothole Precision / Recall / F1: **`82.31%`** / **`76.40%`** / **`0.7924`** (TP=1,861, FN=575)
  - ROC-AUC / PR-AUC: **`0.9829`** / **`0.8584`**

![Training Curves](part42/training_curves.png)
![Validation Confusion Matrix](part42/val_confusion_matrix.png)

---

## Part 4.3 — Test Inference, NMS & AP (`evaluate.py`)

Evaluated on **67 test images** (`179` GT potholes, top-`1000` proposals from `proposals.pkl`):

| Stage | AP@0.50 (All-Pt) | AP@0.50 (11-Pt) | Max Recall | Predictions | TP / FP |
|---|---:|---:|---:|---:|---:|
| Before NMS (`score ≥ 0.05`) | 0.1197 | 0.1741 | 0.6480 | 2,094 | 116 / 1,978 |
| **After NMS (`IoU ≤ 0.30`)** | **0.4990** | **0.4836** | **0.5922** | **356** | **106 / 250** |

### NMS IoU Threshold Ablation

| NMS IoU | AP@0.50 | AP (11-pt) | Max Recall | Boxes / Img |
|---:|---:|---:|---:|---:|
| 0.10 | 0.4975 | 0.4940 | 0.5642 | 3.78 |
| 0.20 | 0.4935 | 0.4891 | 0.5698 | 4.49 |
| **0.30 (default)** | **0.4990** | **0.4836** | **0.5922** | **5.31** |
| 0.40 | 0.4814 | 0.4905 | 0.6089 | 6.66 |
| 0.50 | 0.4327 | 0.4488 | 0.6257 | 8.25 |
| 0.60 | 0.3688 | 0.3894 | 0.6313 | 10.46 |
| 0.70 | 0.3052 | 0.3285 | 0.6425 | 13.66 |

![Precision-Recall Curve](part43/pr_curve.png)
![NMS Ablation](part43/nms_ablation.png)
![Before vs After NMS](part43/nms_comparison.png)
![Test Detections](part43/test_detections.png)
