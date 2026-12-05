# Project 4 Results — Pothole Detection (R-CNN Pipeline)

End-to-end run of Parts **4.1 → 4.2 → 4.3** on the full DTU Potholes dataset (`665` images, `1,739` ground-truth potholes), using the course-standard deterministic split (`train=478`, `val=120`, `test=67`; `test_size=0.1, seed=42`).

---

## Part 4.1 — Object Proposals (Selective Search)

- **Settings:** `fast` mode, longest side resized to `500 px`, `min_box_size=10`, top `K=1000` proposals selected (`max_proposals=2000` evaluated).
- **Dataset split:**
  - `train`: 478 images, 1,233 GT potholes (mean 2.58/img)
  - `val`: 120 images, 327 GT potholes (mean 2.73/img)
  - `test`: 67 images, 179 GT potholes (mean 2.67/img)

### Proposal Recall & MABO on Train Set

| Top-$K$ | Recall@0.50 | Recall@0.70 | MABO |
|---:|---:|---:|---:|
| 50 | 0.3277 | 0.1363 | 0.3704 |
| 100 | 0.5101 | 0.2376 | 0.4811 |
| 200 | 0.6626 | 0.3374 | 0.5705 |
| 300 | 0.7388 | 0.3990 | 0.6122 |
| 500 | 0.8021 | 0.4858 | 0.6525 |
| 750 | 0.8297 | 0.5272 | 0.6727 |
| **1000 (selected)** | **0.8354** | **0.5547** | **0.6821** |
| 1500 | 0.8394 | 0.5726 | 0.6877 |
| 2000 | 0.8394 | 0.5742 | 0.6883 |

### Proposal Labeling (`IoU ≥ 0.5` positive, `IoU < 0.3` negative, `0.3 ≤ IoU < 0.5` ignored)

| Split | Positives | Negatives | Ignored | Neg:Pos Ratio |
|---|---:|---:|---:|---:|
| Train (+ GT boxes) | 10,700 | 285,452 | 11,578 | 26.7 : 1 |
| Val | 2,475 | 68,617 | 3,165 | 27.7 : 1 |
| Test | 1,295 | 40,694 | 1,626 | 31.4 : 1 |

![Ground Truth Examples](part41/gt_examples.png)
![Proposal Recall vs K](part41/proposal_recall_vs_k.png)
![Labeled Proposals Examples](part41/labeled_proposals_examples.png)

---

## Part 4.2 — Proposal Classifier (ResNet-18 Fine-Tuning)

- **Settings:** ImageNet-pretrained `resnet18`, `224×224` warped crops with `16 px` context padding, R-CNN balanced minibatch sampling (`25%` positive / `75%` background, batch size `64`, `600` batches/epoch), 2 epochs frozen backbone (`lr=1e-3`) + 13 epochs full fine-tuning (`lr_backbone=1e-4`, `lr_head=1e-3`, cosine schedule, AMP).
- **Best Validation Checkpoint (Epoch 13):**
  - **Overall Accuracy:** `98.57%`
  - **Balanced Accuracy:** `89.27%`
  - **Background Accuracy:** `99.26%`
  - **Pothole Precision / Recall / F1:** `79.47%` / `79.27%` / **`0.7937`**
  - **ROC-AUC / PR-AUC:** **`0.9867`** / **`0.8665`**

![Training Curves](part42/training_curves.png)
![Validation Confusion Matrix](part42/val_confusion_matrix.png)

---

## Part 4.3 — Test-Set Inference, NMS & Average Precision

Evaluated on all **67 test images** (`179` GT potholes, top-`1000` Selective Search proposals per image):

| Stage | AP@0.50 (All-Pt) | AP@0.50 (11-Pt) | Max Recall | Predictions | TP / FP |
|---|---:|---:|---:|---:|---:|
| Before NMS (`score ≥ 0.05`) | 0.1057 | 0.1565 | 0.6760 | 2,208 | 121 / 2,087 |
| **After NMS (`IoU ≤ 0.30`)** | **0.5117** | **0.5073** | **0.6480** | **353** | **116 / 237** |

- **Multi-IoU (after NMS `IoU ≤ 0.30`):** `AP@0.50 = 0.5117` | `AP@0.75 = 0.0846` | `AP@[.50:.95] = 0.1883`

### NMS IoU Threshold Ablation

| NMS IoU | AP@0.50 | AP (11-pt) | Max Recall | Boxes / Img |
|---:|---:|---:|---:|---:|
| 0.10 | 0.5000 | 0.4846 | 0.5866 | 3.76 |
| 0.20 | 0.5102 | 0.5221 | 0.6201 | 4.27 |
| **0.30 (default)** | **0.5117** | **0.5073** | **0.6480** | **5.27** |
| 0.40 | 0.4724 | 0.4667 | 0.6592 | 6.69 |
| 0.50 | 0.3920 | 0.3911 | 0.6704 | 8.55 |
| 0.60 | 0.3212 | 0.3246 | 0.6760 | 11.16 |
| 0.70 | 0.2552 | 0.2713 | 0.6760 | 14.57 |

![Precision-Recall Curve](part43/pr_curve.png)
![NMS Ablation](part43/nms_ablation.png)
![Before vs After NMS](part43/nms_comparison.png)
![Test Detections](part43/test_detections.png)
