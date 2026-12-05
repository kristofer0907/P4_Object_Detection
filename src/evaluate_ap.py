"""Part 4.3: Pascal VOC / COCO Average Precision evaluation and visualization."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .dataset_utils import ImageRecord, compute_iou_matrix


def compute_average_precision(
    predictions_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ground_truth_by_id: Dict[str, np.ndarray],
    iou_threshold: float = 0.5,
) -> dict:
    """Compute single-class object detection Average Precision (Pascal VOC protocol).

    Args:
        predictions_by_id: dict[image_id] -> (boxes (M, 4), scores (M,))
        ground_truth_by_id: dict[image_id] -> gt_boxes (G, 4)
        iou_threshold: IoU threshold to consider a detection a True Positive (default 0.5).

    Returns:
        Dictionary containing VOC 2010+ all-point AP (`ap`), VOC 2007 11-point AP (`ap_11pt`),
        precision/recall curve arrays, and TP/FP counts.
    """
    # Track which ground-truth boxes have already been matched (one-to-one matching)
    gt_matched: Dict[str, np.ndarray] = {}
    total_gt = 0
    for image_id, gt_boxes in ground_truth_by_id.items():
        gt_arr = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_matched[image_id] = np.zeros((len(gt_arr),), dtype=bool)
        total_gt += len(gt_arr)

    if total_gt == 0:
        raise ValueError("Cannot compute AP: zero ground-truth boxes across dataset.")

    # Pool all predictions across images: (score, image_id, box)
    flat_preds: List[Tuple[float, str, np.ndarray]] = []
    for image_id, (boxes, scores) in predictions_by_id.items():
        boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        for box, score in zip(boxes_arr, scores_arr):
            flat_preds.append((float(score), image_id, box))

    # Sort all detections globally by descending confidence score
    flat_preds.sort(key=lambda item: item[0], reverse=True)

    n_preds = len(flat_preds)
    if n_preds == 0:
        return {
            "iou_threshold": float(iou_threshold),
            "ap": 0.0,
            "ap_11pt": 0.0,
            "max_recall": 0.0,
            "total_gt": int(total_gt),
            "total_predictions": 0,
            "tp": 0,
            "fp": 0,
            "precision": np.zeros((0,), dtype=np.float64),
            "recall": np.zeros((0,), dtype=np.float64),
            "scores": np.zeros((0,), dtype=np.float64),
        }

    tp = np.zeros((n_preds,), dtype=np.float64)
    fp = np.zeros((n_preds,), dtype=np.float64)
    scores_sorted = np.zeros((n_preds,), dtype=np.float64)

    for idx, (score, image_id, pred_box) in enumerate(flat_preds):
        scores_sorted[idx] = score
        gt_boxes = np.asarray(
            ground_truth_by_id.get(image_id, np.zeros((0, 4), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1, 4)

        if len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou_matrix(pred_box.reshape(1, 4), gt_boxes)[0]
        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])

        if best_iou >= iou_threshold and not gt_matched[image_id][best_gt_idx]:
            tp[idx] = 1.0
            gt_matched[image_id][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / float(total_gt)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # VOC 2010+ all-point interpolated AP (area under monotonic precision envelope)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[recall_change_idx + 1] - mrec[recall_change_idx]) * mpre[recall_change_idx + 1]))

    # Classic VOC 2007 11-point interpolated AP
    ap_11pt = 0.0
    for r_level in np.linspace(0.0, 1.0, 11):
        prec_at_r = precision[recall >= r_level]
        ap_11pt += float(prec_at_r.max()) if len(prec_at_r) > 0 else 0.0
    ap_11pt /= 11.0

    return {
        "iou_threshold": float(iou_threshold),
        "ap": ap,
        "ap_11pt": ap_11pt,
        "max_recall": float(recall[-1]),
        "total_gt": int(total_gt),
        "total_predictions": int(n_preds),
        "tp": int(cum_tp[-1]),
        "fp": int(cum_fp[-1]),
        "precision": precision,
        "recall": recall,
        "scores": scores_sorted,
    }


def compute_multi_iou_ap(
    predictions_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ground_truth_by_id: Dict[str, np.ndarray],
) -> dict:
    """Compute AP@0.50, AP@0.75, and COCO-style AP@[0.50:0.95:0.05]."""
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_thresh = {}
    aps = []
    for thr in thresholds:
        res = compute_average_precision(predictions_by_id, ground_truth_by_id, iou_threshold=thr)
        per_thresh[f"{thr:.2f}"] = res["ap"]
        aps.append(res["ap"])

    return {
        "ap50": per_thresh["0.50"],
        "ap75": per_thresh["0.75"],
        "ap_50_95": float(np.mean(aps)),
        "per_iou_threshold": per_thresh,
    }


def plot_pr_curve(
    eval_after_nms: dict,
    eval_before_nms: dict | None,
    output_path: Path | str,
    nms_iou_thresh: float = 0.3,
) -> None:
    """Plot Precision-Recall curve (with optional before-NMS curve for comparison)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    if eval_before_nms is not None and len(eval_before_nms["recall"]) > 0:
        ax.plot(
            eval_before_nms["recall"],
            eval_before_nms["precision"],
            linestyle="--",
            linewidth=1.8,
            color="#9E9E9E",
            label=f"Before NMS (AP@0.5 = {eval_before_nms['ap']:.4f})",
        )

    if len(eval_after_nms["recall"]) > 0:
        rec = eval_after_nms["recall"]
        prec = eval_after_nms["precision"]
        # Monotonic precision envelope for clean shading
        env = prec.copy()
        for i in range(len(env) - 2, -1, -1):
            env[i] = max(env[i], env[i + 1])

        ax.plot(
            rec,
            prec,
            linewidth=2.2,
            color="#1565C0",
            label=f"After NMS (IoU={nms_iou_thresh:.2f}, AP@0.5 = {eval_after_nms['ap']:.4f})",
        )
        ax.fill_between(rec, env, alpha=0.14, color="#1565C0")

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test-Set Pothole Detection Precision-Recall Curve (IoU >= 0.50)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_nms_ablation(ablation_rows: Sequence[dict], output_path: Path | str) -> None:
    """Plot AP@0.50 and max recall across NMS IoU thresholds."""
    thresholds = [r["nms_iou_thresh"] for r in ablation_rows]
    ap50 = [r["ap50"] for r in ablation_rows]
    max_rec = [r["max_recall"] for r in ablation_rows]
    avg_dets = [r["avg_detections_per_image"] for r in ablation_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.plot(thresholds, ap50, marker="o", linewidth=2, color="#1565C0", label="AP @ IoU=0.50")
    ax1.plot(thresholds, max_rec, marker="s", linewidth=2, color="#2E7D32", label="Max Recall")
    ax1.set_xlabel("NMS IoU Threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Detection AP & Recall vs. NMS IoU Threshold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(thresholds, avg_dets, marker="^", linewidth=2, color="#E65100")
    ax2.set_xlabel("NMS IoU Threshold")
    ax2.set_ylabel("Mean Retained Boxes / Image")
    ax2.set_title("Retained Detections per Image vs. NMS Threshold")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def visualize_nms_comparison(
    records: Sequence[ImageRecord],
    raw_preds_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    nms_preds_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    score_thresh: float,
    output_path: Path | str,
    num_examples: int = 3,
    seed: int = 42,
) -> None:
    """Side-by-side visualization of test predictions before vs. after NMS."""
    if not records:
        return
    rng = random.Random(seed)
    chosen = list(records)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    fig, axes = plt.subplots(n, 2, figsize=(11, 4.2 * n))
    if n == 1:
        axes = np.asarray([axes])

    for row_idx, rec in enumerate(chosen):
        img = Image.open(rec.image_path).convert("RGB")
        raw_boxes, raw_scores = raw_preds_by_id[rec.image_id]
        nms_boxes, nms_scores = nms_preds_by_id[rec.image_id]

        raw_keep = raw_scores >= score_thresh
        nms_keep = nms_scores >= score_thresh

        for col_idx, (title_prefix, boxes, scores) in enumerate(
            [
                ("Before NMS", raw_boxes[raw_keep], raw_scores[raw_keep]),
                ("After NMS", nms_boxes[nms_keep], nms_scores[nms_keep]),
            ]
        ):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            # Ground truth in green
            for gt in rec.boxes:
                ax.add_patch(
                    patches.Rectangle(
                        (gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                        linewidth=2.0, edgecolor="#00E676", facecolor="none", linestyle="--",
                    )
                )
            # Predictions in red/orange
            for box, sc in zip(boxes, scores):
                ax.add_patch(
                    patches.Rectangle(
                        (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                        linewidth=1.5, edgecolor="#FF3D00", facecolor="none", alpha=0.85,
                    )
                )
                if col_idx == 1:
                    ax.text(
                        box[0], max(0.0, box[1] - 4), f"{sc:.2f}",
                        color="white", fontsize=8, fontweight="bold",
                        bbox=dict(facecolor="#FF3D00", alpha=0.75, pad=1.2, edgecolor="none"),
                    )
            ax.set_title(
                f"{rec.image_id} — {title_prefix} ({len(boxes)} boxes >= {score_thresh:.2f}, {len(rec.boxes)} GT)",
                fontsize=9.5,
            )
            ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def visualize_test_detections(
    records: Sequence[ImageRecord],
    nms_preds_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    score_thresh: float,
    eval_iou_thresh: float,
    output_path: Path | str,
    num_examples: int = 6,
    seed: int = 42,
) -> None:
    """Grid of test detections showing GT (green), TP (blue), and FP (red)."""
    if not records:
        return
    rng = random.Random(seed)
    chosen = list(records)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, rec in zip(axes_flat, chosen):
        img = Image.open(rec.image_path).convert("RGB")
        ax.imshow(img)

        # Draw GT boxes (dashed green)
        for gt in rec.boxes:
            ax.add_patch(
                patches.Rectangle(
                    (gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                    linewidth=2.0, edgecolor="#00E676", facecolor="none", linestyle="--",
                )
            )

        pred_boxes, pred_scores = nms_preds_by_id[rec.image_id]
        keep = pred_scores >= score_thresh
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]

        # Match predictions to GT for TP/FP coloring
        matched = np.zeros((len(rec.boxes),), dtype=bool)
        n_tp = 0
        n_fp = 0
        for box, sc in zip(pred_boxes, pred_scores):
            is_tp = False
            if len(rec.boxes) > 0:
                ious = compute_iou_matrix(box.reshape(1, 4), rec.boxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= eval_iou_thresh and not matched[best_j]:
                    is_tp = True
                    matched[best_j] = True
            if is_tp:
                n_tp += 1
                color = "#2979FF"
                tag = f"TP {sc:.2f}"
            else:
                n_fp += 1
                color = "#FF1744"
                tag = f"FP {sc:.2f}"

            ax.add_patch(
                patches.Rectangle(
                    (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                    linewidth=2.0, edgecolor=color, facecolor="none",
                )
            )
            ax.text(
                box[0], max(0.0, box[1] - 4), tag,
                color="white", fontsize=8, fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.8, pad=1.2, edgecolor="none"),
            )

        ax.set_title(
            f"{rec.image_id} | GT={len(rec.boxes)} TP={n_tp} FP={n_fp}",
            fontsize=9.5,
        )
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
