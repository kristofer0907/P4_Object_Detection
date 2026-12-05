"""Part 4.3 task 2: From-scratch Non-Maximum Suppression (NMS) implementation."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def compute_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single [x1, y1, x2, y2] box and an array of boxes (M, 4)."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float64)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_box = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter

    iou = np.zeros_like(inter, dtype=np.float64)
    valid = union > 0.0
    iou[valid] = inter[valid] / union[valid]
    return iou


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.0,
    max_detections: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply greedy Non-Maximum Suppression to discard overlapping detections.

    Args:
        boxes: Float array of shape (N, 4) in [x1, y1, x2, y2] format.
        scores: Float array of shape (N,) with confidence scores.
        iou_threshold: Suppress remaining boxes whose IoU with a kept box > iou_threshold.
        score_threshold: Discard boxes with score < score_threshold before NMS.
        max_detections: Optional cap on number of returned detections.

    Returns:
        kept_boxes: (K, 4) float32 array of surviving boxes.
        kept_scores: (K,) float32 array of surviving scores (sorted descending).
        kept_indices: (K,) int64 indices into the original input arrays.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError(f"Mismatched lengths: boxes={len(boxes)} vs scores={len(scores)}")

    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    # Step 1: Confidence threshold filtering
    valid_indices = np.where(scores >= score_threshold)[0]
    if len(valid_indices) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    # Step 2: Sort candidates by descending confidence score
    order = valid_indices[np.argsort(-scores[valid_indices], kind="mergesort")]
    kept: list[int] = []

    # Step 3: Iteratively pick highest-scoring box and suppress high-IoU neighbors
    while len(order) > 0:
        best_idx = int(order[0])
        kept.append(best_idx)
        if max_detections is not None and len(kept) >= max_detections:
            break
        if len(order) == 1:
            break

        rest_indices = order[1:]
        ious = compute_iou_one_to_many(boxes[best_idx], boxes[rest_indices])
        order = rest_indices[ious <= iou_threshold]

    kept_arr = np.asarray(kept, dtype=np.int64)
    return boxes[kept_arr], scores[kept_arr], kept_arr
