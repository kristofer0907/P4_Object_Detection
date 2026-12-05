"""Part 4.3 (tasks 1, 2, 3): Test-set inference, from-scratch NMS, and Pascal VOC AP evaluation.

Uses the exact test split from `utils.get_splits()`, raw test proposals from `proposals.pkl`,
and the same cropping/preprocessing from `dataset.py` as training.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

from dataset import SingleImageProposalDataset, eval_transform, load_image
from label_proposals import N_KEEP
from model import ProposalClassifier
from nms import compute_iou_one_to_many, non_max_suppression
from utils import DATA_ROOT, get_splits, load_annotation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project 4.3: Run trained CNN on test set, apply NMS, and compute AP."
    )
    parser.add_argument("--proposals-path", type=Path, default=Path("proposals.pkl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/part42/best_detector.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--output-dir", type=Path, default=Path("results/part43"))
    parser.add_argument(
        "--num-proposals",
        type=int,
        default=N_KEEP,
        help=f"Top-K proposals per test image (default: {N_KEEP}, matching label_proposals.N_KEEP).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--nms-iou-thresh", type=float, default=0.3)
    parser.add_argument(
        "--ap-score-thresh",
        type=float,
        default=0.05,
        help="Low pre-NMS score threshold so the full PR curve is traced for AP.",
    )
    parser.add_argument(
        "--vis-score-thresh",
        type=float,
        default=0.5,
        help="Score threshold used for qualitative visualizations.",
    )
    parser.add_argument("--eval-iou-thresh", type=float, default=0.5)
    parser.add_argument(
        "--reuse-raw-scores",
        action="store_true",
        help="Reuse cached raw test scores instead of re-running CNN inference.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def compute_average_precision(
    predictions_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ground_truth_by_fn: Dict[str, np.ndarray],
    iou_threshold: float = 0.5,
) -> dict:
    """Compute single-class object detection Average Precision (Pascal VOC protocol).

    Returns both VOC 2010+ all-point interpolated AP (`ap`) and VOC 2007 11-point AP (`ap_11pt`).
    """
    gt_matched: Dict[str, np.ndarray] = {}
    total_gt = 0
    for fn, gt_boxes in ground_truth_by_fn.items():
        gt_arr = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_matched[fn] = np.zeros((len(gt_arr),), dtype=bool)
        total_gt += len(gt_arr)

    if total_gt == 0:
        raise ValueError("Cannot compute AP: zero ground-truth boxes across test set.")

    flat_preds: List[Tuple[float, str, np.ndarray]] = []
    for fn, (boxes, scores) in predictions_by_fn.items():
        boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        for box, score in zip(boxes_arr, scores_arr):
            flat_preds.append((float(score), fn, box))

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

    for idx, (score, fn, pred_box) in enumerate(flat_preds):
        scores_sorted[idx] = score
        gt_boxes = np.asarray(
            ground_truth_by_fn.get(fn, np.zeros((0, 4), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1, 4)

        if len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou_one_to_many(pred_box, gt_boxes)
        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])

        if best_iou >= iou_threshold and not gt_matched[fn][best_gt_idx]:
            tp[idx] = 1.0
            gt_matched[fn][best_gt_idx] = True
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
    predictions_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ground_truth_by_fn: Dict[str, np.ndarray],
) -> dict:
    """Compute AP@0.50, AP@0.75, and COCO-style AP@[0.50:0.95:0.05]."""
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_thresh = {}
    aps = []
    for thr in thresholds:
        res = compute_average_precision(predictions_by_fn, ground_truth_by_fn, iou_threshold=thr)
        per_thresh[f"{thr:.2f}"] = res["ap"]
        aps.append(res["ap"])

    return {
        "ap50": per_thresh["0.50"],
        "ap75": per_thresh["0.75"],
        "ap_50_95": float(np.mean(aps)),
        "per_iou_threshold": per_thresh,
    }


@torch.no_grad()
def score_test_proposals(
    model: torch.nn.Module,
    test_fns: Sequence[str],
    proposals: Dict[str, np.ndarray],
    img_dir: str,
    num_proposals: int,
    context_pad: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Run the trained CNN classifier on top-K proposals for each test image."""
    model.eval()
    pin_memory = device.type == "cuda"
    raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for fn in tqdm(test_fns, desc="Inference (test images)", unit="img"):
        boxes = np.asarray(proposals[fn][:num_proposals], dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            raw_preds[fn] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
            continue

        img = load_image(fn, img_dir=img_dir)
        ds = SingleImageProposalDataset(
            img=img,
            boxes=boxes,
            transform=eval_transform,
            context_pad=context_pad,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        probs_chunks = []
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=device.type):
                    logits = model(batch)
            else:
                logits = model(batch)
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            probs_chunks.append(probs.cpu().numpy())

        scores = np.concatenate(probs_chunks, axis=0).astype(np.float32)
        raw_preds[fn] = (boxes, scores)

    return raw_preds


def apply_nms_to_split(
    raw_preds_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    iou_threshold: float,
    score_threshold: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Apply from-scratch NMS independently to every image's predictions."""
    nms_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for fn, (boxes, scores) in raw_preds_by_fn.items():
        k_boxes, k_scores, _ = non_max_suppression(
            boxes=boxes,
            scores=scores,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
        )
        nms_preds[fn] = (k_boxes, k_scores)
    return nms_preds


def plot_pr_curve(
    eval_after_nms: dict,
    eval_before_nms: dict | None,
    output_path: Path | str,
    nms_iou_thresh: float = 0.3,
) -> None:
    """Plot Precision-Recall curve (with before-NMS baseline for comparison)."""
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
    """Plot AP@0.50, max recall, and retained boxes/image across NMS IoU thresholds."""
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
    test_fns: Sequence[str],
    gt_by_fn: Dict[str, np.ndarray],
    raw_preds_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    nms_preds_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    img_dir: str,
    score_thresh: float,
    output_path: Path | str,
    num_examples: int = 3,
    seed: int = 42,
) -> None:
    """Side-by-side visualization of test predictions before vs. after NMS."""
    if not test_fns:
        return
    rng = random.Random(seed)
    chosen = list(test_fns)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    fig, axes = plt.subplots(n, 2, figsize=(11, 4.2 * n))
    if n == 1:
        axes = np.asarray([axes])

    for row_idx, fn in enumerate(chosen):
        img = load_image(fn, img_dir=img_dir)
        gt_boxes = gt_by_fn[fn]
        raw_boxes, raw_scores = raw_preds_by_fn[fn]
        nms_boxes, nms_scores = nms_preds_by_fn[fn]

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
            for gt in gt_boxes:
                ax.add_patch(
                    patches.Rectangle(
                        (gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                        linewidth=2.0, edgecolor="#00E676", facecolor="none", linestyle="--",
                    )
                )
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
                f"{fn} — {title_prefix} ({len(boxes)} boxes >= {score_thresh:.2f}, {len(gt_boxes)} GT)",
                fontsize=9.5,
            )
            ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def visualize_test_detections(
    test_fns: Sequence[str],
    gt_by_fn: Dict[str, np.ndarray],
    nms_preds_by_fn: Dict[str, Tuple[np.ndarray, np.ndarray]],
    img_dir: str,
    score_thresh: float,
    eval_iou_thresh: float,
    output_path: Path | str,
    num_examples: int = 6,
    seed: int = 42,
) -> None:
    """Grid of test detections showing GT (dashed green), TP (blue), and FP (red)."""
    if not test_fns:
        return
    rng = random.Random(seed)
    chosen = list(test_fns)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, fn in zip(axes_flat, chosen):
        img = load_image(fn, img_dir=img_dir)
        gt_boxes = gt_by_fn[fn]
        ax.imshow(img)

        for gt in gt_boxes:
            ax.add_patch(
                patches.Rectangle(
                    (gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                    linewidth=2.0, edgecolor="#00E676", facecolor="none", linestyle="--",
                )
            )

        pred_boxes, pred_scores = nms_preds_by_fn[fn]
        keep = pred_scores >= score_thresh
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]

        matched = np.zeros((len(gt_boxes),), dtype=bool)
        n_tp = 0
        n_fp = 0
        for box, sc in zip(pred_boxes, pred_scores):
            is_tp = False
            if len(gt_boxes) > 0:
                ious = compute_iou_one_to_many(box, gt_boxes)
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

        ax.set_title(f"{fn} | GT={len(gt_boxes)} TP={n_tp} FP={n_fp}", fontsize=9.5)
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_raw_scores(path: Path, raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
    payload = {}
    for fn, (boxes, scores) in raw_preds.items():
        payload[f"{fn}__boxes"] = boxes
        payload[f"{fn}__scores"] = scores
    np.savez_compressed(path, **payload)


def _load_raw_scores(path: Path, test_fns: Sequence[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    data = np.load(path)
    return {fn: (data[f"{fn}__boxes"], data[f"{fn}__scores"]) for fn in test_fns}


def _strip_arrays(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k not in ("precision", "recall", "scores")}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    ann_dir = os.path.join(str(args.data_dir), "annotations")
    img_dir = os.path.join(str(args.data_dir), "images")

    _, _, test_xmls = get_splits(ann_dir=ann_dir)
    test_fns: List[str] = []
    gt_by_fn: Dict[str, np.ndarray] = {}
    for xml in test_xmls:
        fn, gt_boxes = load_annotation(xml, ann_dir=ann_dir)
        test_fns.append(fn)
        gt_by_fn[fn] = gt_boxes

    print(
        f"[4.3] Loaded test split: {len(test_fns)} images, "
        f"{sum(len(b) for b in gt_by_fn.values())} GT potholes."
    )

    raw_cache_path = args.output_dir / "test_raw_predictions.npz"
    if args.reuse_raw_scores and raw_cache_path.is_file():
        print(f"[4.3] Loading cached raw test scores from {raw_cache_path} ...")
        raw_preds_by_fn = _load_raw_scores(raw_cache_path, test_fns)
        ckpt_meta = {"checkpoint": str(args.checkpoint)}
    else:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found at {args.checkpoint}. Run train.py first."
            )
        with open(args.proposals_path, "rb") as f:
            proposals = pickle.load(f)

        print(f"[4.3] Loading checkpoint from {args.checkpoint} on {device} ...")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        context_pad = int(ckpt.get("context_pad", 0))
        model = ProposalClassifier(
            backbone_name=ckpt["backbone"],
            num_classes=int(ckpt.get("num_classes", 2)),
            pretrained=False,
            dropout=float(ckpt.get("dropout", 0.2)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        raw_preds_by_fn = score_test_proposals(
            model=model,
            test_fns=test_fns,
            proposals=proposals,
            img_dir=img_dir,
            num_proposals=args.num_proposals,
            context_pad=context_pad,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )
        _save_raw_scores(raw_cache_path, raw_preds_by_fn)
        ckpt_meta = {
            "checkpoint": str(args.checkpoint),
            "backbone": ckpt["backbone"],
            "context_pad": context_pad,
            "trained_epoch": int(ckpt["epoch"]),
        }

    # Baseline AP before NMS (filtered only at ap_score_thresh)
    filtered_before_nms = {
        fn: (boxes[scores >= args.ap_score_thresh], scores[scores >= args.ap_score_thresh])
        for fn, (boxes, scores) in raw_preds_by_fn.items()
    }
    eval_before_nms = compute_average_precision(
        filtered_before_nms, gt_by_fn, iou_threshold=args.eval_iou_thresh
    )

    # Apply from-scratch NMS and evaluate AP
    nms_preds_by_fn = apply_nms_to_split(
        raw_preds_by_fn,
        iou_threshold=args.nms_iou_thresh,
        score_threshold=args.ap_score_thresh,
    )
    eval_after_nms = compute_average_precision(
        nms_preds_by_fn, gt_by_fn, iou_threshold=args.eval_iou_thresh
    )
    multi_iou = compute_multi_iou_ap(nms_preds_by_fn, gt_by_fn)

    print("\n[4.3] Test-Set Object Detection Evaluation:")
    print(
        f"  Before NMS (score >= {args.ap_score_thresh:.2f}): "
        f"AP@{args.eval_iou_thresh:.2f} = {eval_before_nms['ap']:.4f} "
        f"(11-pt = {eval_before_nms['ap_11pt']:.4f}, "
        f"preds = {eval_before_nms['total_predictions']:,}, max_recall = {eval_before_nms['max_recall']:.4f})"
    )
    print(
        f"  After NMS  (IoU <= {args.nms_iou_thresh:.2f}):   "
        f"AP@{args.eval_iou_thresh:.2f} = {eval_after_nms['ap']:.4f} "
        f"(11-pt = {eval_after_nms['ap_11pt']:.4f}, "
        f"preds = {eval_after_nms['total_predictions']:,}, max_recall = {eval_after_nms['max_recall']:.4f})"
    )
    print(
        f"  Multi-IoU (after NMS):  "
        f"AP@0.50 = {multi_iou['ap50']:.4f} | AP@0.75 = {multi_iou['ap75']:.4f} | "
        f"AP@[.50:.95] = {multi_iou['ap_50_95']:.4f}"
    )

    # NMS IoU threshold sensitivity sweep
    nms_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    if args.nms_iou_thresh not in nms_grid:
        nms_grid = sorted(nms_grid + [args.nms_iou_thresh])

    ablation_rows = []
    print("\n[4.3] NMS IoU Threshold Sensitivity Analysis:")
    print(f"  {'NMS IoU':>8s} | {'AP@0.50':>8s} | {'AP_11pt':>8s} | {'MaxRec':>8s} | {'Boxes/Img':>9s}")
    print("  " + "-" * 52)
    for thr in nms_grid:
        preds_thr = apply_nms_to_split(
            raw_preds_by_fn, iou_threshold=thr, score_threshold=args.ap_score_thresh
        )
        ev = compute_average_precision(preds_thr, gt_by_fn, iou_threshold=args.eval_iou_thresh)
        avg_boxes = ev["total_predictions"] / max(1, len(test_fns))
        ablation_rows.append(
            {
                "nms_iou_thresh": float(thr),
                "ap50": ev["ap"],
                "ap_11pt": ev["ap_11pt"],
                "max_recall": ev["max_recall"],
                "total_predictions": ev["total_predictions"],
                "avg_detections_per_image": float(avg_boxes),
            }
        )
        marker = "  <-- default" if abs(thr - args.nms_iou_thresh) < 1e-6 else ""
        print(
            f"  {thr:8.2f} | {ev['ap']:8.4f} | {ev['ap_11pt']:8.4f} | "
            f"{ev['max_recall']:8.4f} | {avg_boxes:9.2f}{marker}"
        )

    # Save report figures
    plot_pr_curve(
        eval_after_nms=eval_after_nms,
        eval_before_nms=eval_before_nms,
        output_path=args.output_dir / "pr_curve.png",
        nms_iou_thresh=args.nms_iou_thresh,
    )
    plot_nms_ablation(ablation_rows, args.output_dir / "nms_ablation.png")
    visualize_nms_comparison(
        test_fns=test_fns,
        gt_by_fn=gt_by_fn,
        raw_preds_by_fn=raw_preds_by_fn,
        nms_preds_by_fn=nms_preds_by_fn,
        img_dir=img_dir,
        score_thresh=args.vis_score_thresh,
        output_path=args.output_dir / "nms_comparison.png",
        num_examples=min(3, len(test_fns)),
        seed=args.seed,
    )
    visualize_test_detections(
        test_fns=test_fns,
        gt_by_fn=gt_by_fn,
        nms_preds_by_fn=nms_preds_by_fn,
        img_dir=img_dir,
        score_thresh=args.vis_score_thresh,
        eval_iou_thresh=args.eval_iou_thresh,
        output_path=args.output_dir / "test_detections.png",
        num_examples=min(6, len(test_fns)),
        seed=args.seed,
    )

    summary = {
        "config": {
            **ckpt_meta,
            "proposals_path": str(args.proposals_path),
            "num_proposals": args.num_proposals,
            "nms_iou_thresh": args.nms_iou_thresh,
            "ap_score_thresh": args.ap_score_thresh,
            "vis_score_thresh": args.vis_score_thresh,
            "eval_iou_thresh": args.eval_iou_thresh,
            "num_test_images": len(test_fns),
        },
        "before_nms": _strip_arrays(eval_before_nms),
        "after_nms": _strip_arrays(eval_after_nms),
        "multi_iou_after_nms": multi_iou,
        "nms_ablation": ablation_rows,
    }
    with open(args.output_dir / "part43_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[4.3] Saved PR curve, NMS plots, test detections, and summary -> {args.output_dir}")


if __name__ == "__main__":
    main()
