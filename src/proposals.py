"""Part 4.1: Object proposal extraction (Selective Search), evaluation, and labeling."""

from __future__ import annotations

import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

from .dataset_utils import ImageRecord, compute_iou_matrix


def extract_selective_search_boxes(
    image_path: str,
    mode: str = "fast",
    max_dim: int = 500,
    min_box_size: int = 10,
    max_proposals: int = 2000,
) -> np.ndarray:
    """Run OpenCV Selective Search on one image and return [x1, y1, x2, y2] float32 boxes.

    Resizes the image so its longest side is at most `max_dim` (if > 0) for speed,
    runs Selective Search, rescales boxes back to original pixel coordinates,
    filters tiny/duplicate boxes while preserving Selective Search priority order,
    and truncates to `max_proposals`.
    """
    if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "segmentation"):
        raise RuntimeError(
            "OpenCV Selective Search requires opencv-contrib-python (or "
            "opencv-contrib-python-headless). Install it via: "
            "pip install opencv-contrib-python-headless"
        )

    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"OpenCV failed to read image: {image_path}")

    orig_h, orig_w = img_bgr.shape[:2]
    scale = 1.0
    if max_dim > 0 and max(orig_h, orig_w) > max_dim:
        scale = float(max_dim) / float(max(orig_h, orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        work_img = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        work_img = img_bgr

    # Keep OpenCV single-threaded inside worker processes to avoid oversubscription
    cv2.setNumThreads(1)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(work_img)
    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    elif mode == "quality":
        ss.switchToSelectiveSearchQuality()
    else:
        raise ValueError(f"Unsupported Selective Search mode: '{mode}'. Use 'fast' or 'quality'.")

    rects = ss.process()  # shape (M, 4) in [x, y, w, h]
    if rects is None or len(rects) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    rects = np.asarray(rects, dtype=np.float32).reshape(-1, 4)
    # Convert [x, y, w, h] -> [x1, y1, x2, y2] in original image coordinates
    inv_scale = 1.0 / scale
    x1 = np.clip(rects[:, 0] * inv_scale, 0.0, float(orig_w))
    y1 = np.clip(rects[:, 1] * inv_scale, 0.0, float(orig_h))
    x2 = np.clip((rects[:, 0] + rects[:, 2]) * inv_scale, 0.0, float(orig_w))
    y2 = np.clip((rects[:, 1] + rects[:, 3]) * inv_scale, 0.0, float(orig_h))

    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # Filter out tiny boxes and deduplicate in original Selective Search order
    seen = set()
    kept: List[np.ndarray] = []
    for box in boxes:
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        if bw < min_box_size or bh < min_box_size:
            continue
        key = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
        if key in seen:
            continue
        seen.add(key)
        kept.append(box)
        if len(kept) >= max_proposals:
            break

    if not kept:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(kept, dtype=np.float32)


def _worker_extract(args: Tuple[str, str, str, int, int, int]) -> Tuple[str, np.ndarray]:
    image_id, image_path, mode, max_dim, min_box_size, max_proposals = args
    boxes = extract_selective_search_boxes(
        image_path=image_path,
        mode=mode,
        max_dim=max_dim,
        min_box_size=min_box_size,
        max_proposals=max_proposals,
    )
    return image_id, boxes


def extract_proposals_for_records(
    records: Sequence[ImageRecord],
    mode: str = "fast",
    max_dim: int = 500,
    min_box_size: int = 10,
    max_proposals: int = 2000,
    num_workers: int = 4,
    desc: str = "Extracting proposals",
) -> Dict[str, np.ndarray]:
    """Extract Selective Search proposals for a list of ImageRecords."""
    tasks = [
        (rec.image_id, rec.image_path, mode, max_dim, min_box_size, max_proposals)
        for rec in records
    ]
    results: Dict[str, np.ndarray] = {}

    if num_workers <= 1 or len(tasks) <= 1:
        for t in tqdm(tasks, desc=desc, unit="img"):
            image_id, boxes = _worker_extract(t)
            results[image_id] = boxes
    else:
        max_workers = min(num_workers, os.cpu_count() or 1, len(tasks))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for image_id, boxes in tqdm(
                executor.map(_worker_extract, tasks),
                total=len(tasks),
                desc=desc,
                unit="img",
            ):
                results[image_id] = boxes

    return results


def evaluate_proposals(
    records: Sequence[ImageRecord],
    proposals_by_id: Dict[str, np.ndarray],
    k_values: Sequence[int],
    iou_thresholds: Sequence[float] = (0.5, 0.7),
) -> dict:
    """Evaluate proposal recall and MABO across top-K cutoffs on a set of images."""
    total_gt = sum(len(r.boxes) for r in records)
    if total_gt == 0:
        raise ValueError("Cannot evaluate proposals: zero ground-truth boxes in records.")

    # Precompute IoU matrices once per image (GT x Proposals)
    iou_per_image: List[np.ndarray] = []
    proposal_counts: List[int] = []
    for rec in records:
        props = proposals_by_id.get(rec.image_id, np.zeros((0, 4), dtype=np.float32))
        proposal_counts.append(len(props))
        if len(rec.boxes) > 0:
            iou_per_image.append(compute_iou_matrix(rec.boxes, props))

    by_k: Dict[str, dict] = {}
    for k in k_values:
        best_ious: List[float] = []
        for iou_mat in iou_per_image:
            if iou_mat.shape[1] == 0:
                best_ious.extend([0.0] * iou_mat.shape[0])
            else:
                sub = iou_mat[:, :k]
                best_ious.extend(sub.max(axis=1).tolist())

        best_ious_arr = np.asarray(best_ious, dtype=np.float64)
        recalls = {
            f"recall@{thr:.2f}": float((best_ious_arr >= thr).mean())
            for thr in iou_thresholds
        }
        by_k[str(k)] = {
            "k": int(k),
            "mabo": float(best_ious_arr.mean()),
            **recalls,
        }

    return {
        "num_images": len(records),
        "total_gt_boxes": int(total_gt),
        "proposals_per_image": {
            "min": int(min(proposal_counts)) if proposal_counts else 0,
            "median": float(np.median(proposal_counts)) if proposal_counts else 0.0,
            "mean": float(np.mean(proposal_counts)) if proposal_counts else 0.0,
            "max": int(max(proposal_counts)) if proposal_counts else 0,
        },
        "by_k": by_k,
    }


def assign_proposal_labels(
    records: Sequence[ImageRecord],
    proposals_by_id: Dict[str, np.ndarray],
    num_proposals: int = 1000,
    pos_iou_thresh: float = 0.5,
    neg_iou_low: float = 0.0,
    neg_iou_high: float = 0.3,
    include_gt: bool = False,
) -> Tuple[Dict[str, dict], dict]:
    """Assign class/background labels to top-K proposals for each image.

    Label convention:
        1  -> pothole (max IoU with any GT box >= pos_iou_thresh)
        0  -> background (neg_iou_low <= max IoU < neg_iou_high)
       -1  -> ignored gray zone (neg_iou_high <= max IoU < pos_iou_thresh or < neg_iou_low)

    Returns:
        labeled_by_id: dict[image_id] -> {boxes, labels, max_ious, is_gt}
        stats: summary counts of positive, negative, and ignored proposals
    """
    labeled_by_id: Dict[str, dict] = {}
    total_pos = 0
    total_neg = 0
    total_ign = 0
    total_gt_added = 0

    for rec in records:
        props = proposals_by_id.get(rec.image_id, np.zeros((0, 4), dtype=np.float32))
        props = props[:num_proposals].astype(np.float32)

        if len(props) > 0 and len(rec.boxes) > 0:
            iou_mat = compute_iou_matrix(props, rec.boxes)
            max_ious = iou_mat.max(axis=1).astype(np.float32)
        else:
            max_ious = np.zeros((len(props),), dtype=np.float32)

        labels = np.full((len(props),), -1, dtype=np.int64)
        labels[max_ious >= pos_iou_thresh] = 1
        neg_mask = (max_ious >= neg_iou_low) & (max_ious < neg_iou_high)
        labels[neg_mask] = 0
        is_gt = np.zeros((len(props),), dtype=bool)

        if include_gt and len(rec.boxes) > 0:
            gt_boxes = rec.boxes.astype(np.float32)
            gt_labels = np.ones((len(gt_boxes),), dtype=np.int64)
            gt_ious = np.ones((len(gt_boxes),), dtype=np.float32)
            gt_flags = np.ones((len(gt_boxes),), dtype=bool)

            props = np.concatenate([props, gt_boxes], axis=0)
            labels = np.concatenate([labels, gt_labels], axis=0)
            max_ious = np.concatenate([max_ious, gt_ious], axis=0)
            is_gt = np.concatenate([is_gt, gt_flags], axis=0)
            total_gt_added += len(gt_boxes)

        total_pos += int((labels == 1).sum())
        total_neg += int((labels == 0).sum())
        total_ign += int((labels == -1).sum())

        labeled_by_id[rec.image_id] = {
            "boxes": props,
            "labels": labels,
            "max_ious": max_ious,
            "is_gt": is_gt,
        }

    kept_total = total_pos + total_neg
    stats = {
        "num_images": len(records),
        "num_proposals_cap": int(num_proposals),
        "include_gt": bool(include_gt),
        "gt_boxes_added": int(total_gt_added),
        "positive_proposals": int(total_pos),
        "negative_proposals": int(total_neg),
        "ignored_proposals": int(total_ign),
        "positive_fraction_of_labeled": float(total_pos / kept_total) if kept_total > 0 else 0.0,
        "neg_to_pos_ratio": float(total_neg / total_pos) if total_pos > 0 else float("inf"),
    }
    return labeled_by_id, stats


def save_proposal_cache(
    cache_dir: Path | str,
    splits: Dict[str, List[ImageRecord]],
    labeled_splits: Dict[str, Dict[str, dict]],
    raw_proposals_splits: Dict[str, Dict[str, np.ndarray]],
    config_meta: dict,
) -> None:
    """Persist split metadata, raw top-K proposals, and labeled proposals to disk."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "config": config_meta,
        "splits": {
            split_name: [rec.to_dict() for rec in records]
            for split_name, records in splits.items()
        },
    }
    with open(cache_dir / "splits_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for split_name, records in splits.items():
        npz_dict = {}
        for rec in records:
            img_id = rec.image_id
            raw_boxes = raw_proposals_splits[split_name].get(
                img_id, np.zeros((0, 4), dtype=np.float32)
            )
            lab = labeled_splits[split_name][img_id]
            npz_dict[f"{img_id}__raw_boxes"] = raw_boxes.astype(np.float32)
            npz_dict[f"{img_id}__boxes"] = lab["boxes"].astype(np.float32)
            npz_dict[f"{img_id}__labels"] = lab["labels"].astype(np.int64)
            npz_dict[f"{img_id}__max_ious"] = lab["max_ious"].astype(np.float32)
            npz_dict[f"{img_id}__is_gt"] = lab["is_gt"].astype(np.bool_)
        np.savez_compressed(cache_dir / f"proposals_{split_name}.npz", **npz_dict)


def load_proposal_cache(
    cache_dir: Path | str,
    split_name: str,
) -> Tuple[List[ImageRecord], Dict[str, dict], dict]:
    """Load cached records and proposals for a given split ('train', 'val', or 'test')."""
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "splits_metadata.json"
    npz_path = cache_dir / f"proposals_{split_name}.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"Proposal cache not found in {cache_dir} for split '{split_name}'. "
            "Run Part 4.1 first (python -m src.run_part41)."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    records = [ImageRecord.from_dict(d) for d in meta["splits"][split_name]]
    data = np.load(npz_path)

    proposals_by_id: Dict[str, dict] = {}
    for rec in records:
        img_id = rec.image_id
        proposals_by_id[img_id] = {
            "raw_boxes": data[f"{img_id}__raw_boxes"],
            "boxes": data[f"{img_id}__boxes"],
            "labels": data[f"{img_id}__labels"],
            "max_ious": data[f"{img_id}__max_ious"],
            "is_gt": data[f"{img_id}__is_gt"],
        }
    return records, proposals_by_id, meta["config"]


def plot_proposal_recall_curves(
    eval_results: dict,
    selected_k: int,
    output_path: Path | str,
) -> None:
    """Plot Recall@IoU and MABO vs number of proposals K."""
    by_k = eval_results["by_k"]
    ks = sorted(int(k) for k in by_k.keys())
    recall_50 = [by_k[str(k)]["recall@0.50"] for k in ks]
    recall_70 = [by_k[str(k)].get("recall@0.70", 0.0) for k in ks]
    mabo = [by_k[str(k)]["mabo"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(ks, recall_50, marker="o", linewidth=2, label="Recall @ IoU >= 0.50")
    ax1.plot(ks, recall_70, marker="s", linewidth=2, label="Recall @ IoU >= 0.70")
    ax1.axvline(selected_k, color="gray", linestyle="--", label=f"Selected K = {selected_k}")
    ax1.set_xlabel("Number of Proposals (K)")
    ax1.set_ylabel("Recall")
    ax1.set_title("Proposal Recall vs. Number of Proposals (Train)")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    ax2.plot(ks, mabo, marker="^", linewidth=2, color="#E65100", label="MABO")
    ax2.axvline(selected_k, color="gray", linestyle="--", label=f"Selected K = {selected_k}")
    ax2.set_xlabel("Number of Proposals (K)")
    ax2.set_ylabel("Mean Average Best Overlap (MABO)")
    ax2.set_title("Proposal Localization Quality (MABO) vs. K")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def visualize_labeled_proposals(
    records: Sequence[ImageRecord],
    labeled_by_id: Dict[str, dict],
    output_path: Path | str,
    num_examples: int = 4,
    max_pos_draw: int = 15,
    max_neg_draw: int = 20,
    seed: int = 42,
) -> None:
    """Visualize GT (lime), positive proposals (cyan), and sample negative proposals (red)."""
    if not records:
        return
    rng = random.Random(seed)
    chosen = list(records)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, rec in zip(axes_flat, chosen):
        img = Image.open(rec.image_path).convert("RGB")
        ax.imshow(img)
        lab = labeled_by_id[rec.image_id]
        boxes = lab["boxes"]
        labels = lab["labels"]
        is_gt = lab["is_gt"]

        pos_idx = np.where((labels == 1) & (~is_gt))[0]
        neg_idx = np.where(labels == 0)[0]

        if len(neg_idx) > max_neg_draw:
            neg_idx = np.asarray(rng.sample(neg_idx.tolist(), max_neg_draw))
        if len(pos_idx) > max_pos_draw:
            pos_idx = np.asarray(rng.sample(pos_idx.tolist(), max_pos_draw))

        for i in neg_idx:
            x1, y1, x2, y2 = boxes[i]
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=0.8, edgecolor="#FF5252", facecolor="none", alpha=0.55,
                )
            )
        for i in pos_idx:
            x1, y1, x2, y2 = boxes[i]
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=1.3, edgecolor="#00B0FF", facecolor="none", alpha=0.85,
                )
            )
        for box in rec.boxes:
            x1, y1, x2, y2 = box
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2.2, edgecolor="#00E676", facecolor="none",
                )
            )

        n_pos_total = int(((labels == 1) & (~is_gt)).sum())
        n_neg_total = int((labels == 0).sum())
        ax.set_title(
            f"{rec.image_id}: GT={len(rec.boxes)} (green) | Pos={n_pos_total} (blue) | Neg={n_neg_total} (red)",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
