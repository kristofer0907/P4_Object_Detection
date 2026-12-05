"""CLI entrypoint for Project 4.3: Test-set inference, NMS, and AP evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .detector_dataset import SingleImageProposalDataset, build_transforms
from .evaluate_ap import (
    compute_average_precision,
    compute_multi_iou_ap,
    plot_nms_ablation,
    plot_pr_curve,
    visualize_nms_comparison,
    visualize_test_detections,
)
from .model import ProposalClassifier
from .nms import non_max_suppression
from .proposals import load_proposal_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project 4.3: Run trained detector on test set, apply NMS, and compute AP."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.DEFAULT_RESULTS_DIR,
        help="Base results directory (reads Part 4.1 cache and Part 4.2 checkpoint).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained checkpoint (default: <results-dir>/part42/best_detector.pt).",
    )
    parser.add_argument(
        "--num-proposals",
        type=int,
        default=0,
        help="Top-K proposals per test image (0 = use num_proposals from Part 4.1 config).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--nms-iou-thresh", type=float, default=config.DEFAULT_NMS_IOU_THRESH)
    parser.add_argument(
        "--ap-score-thresh",
        type=float,
        default=config.DEFAULT_AP_SCORE_THRESH,
        help="Low pre-NMS score filter for full PR curve & AP computation.",
    )
    parser.add_argument(
        "--vis-score-thresh",
        type=float,
        default=config.DEFAULT_VIS_SCORE_THRESH,
        help="Confidence threshold used for visual examples.",
    )
    parser.add_argument("--eval-iou-thresh", type=float, default=config.DEFAULT_EVAL_IOU_THRESH)
    parser.add_argument(
        "--reuse-raw-scores",
        action="store_true",
        help="Reuse cached raw test proposal scores if available instead of re-running CNN.",
    )
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


@torch.no_grad()
def score_proposals_for_split(
    model: torch.nn.Module,
    records,
    proposals_by_id: Dict[str, dict],
    num_proposals: int,
    image_size: int,
    context_pad: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Run the trained CNN classifier on top-K proposals for each image."""
    model.eval()
    eval_tf = build_transforms(image_size=image_size, train=False)
    pin_memory = device.type == "cuda"
    raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for rec in tqdm(records, desc="Inference (test images)", unit="img"):
        boxes = proposals_by_id[rec.image_id]["raw_boxes"][:num_proposals].astype(np.float32)
        if len(boxes) == 0:
            raw_preds[rec.image_id] = (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
            continue

        with Image.open(rec.image_path) as img:
            rgb = img.convert("RGB")

        ds = SingleImageProposalDataset(
            image=rgb,
            boxes=boxes,
            transform=eval_tf,
            image_size=image_size,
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
        raw_preds[rec.image_id] = (boxes, scores)

    return raw_preds


def apply_nms_to_split(
    raw_preds_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    iou_threshold: float,
    score_threshold: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Apply from-scratch NMS independently to every image's predictions."""
    nms_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for image_id, (boxes, scores) in raw_preds_by_id.items():
        k_boxes, k_scores, _ = non_max_suppression(
            boxes=boxes,
            scores=scores,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
        )
        nms_preds[image_id] = (k_boxes, k_scores)
    return nms_preds


def _save_raw_scores(path: Path, raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
    payload = {}
    for img_id, (boxes, scores) in raw_preds.items():
        payload[f"{img_id}__boxes"] = boxes
        payload[f"{img_id}__scores"] = scores
    np.savez_compressed(path, **payload)


def _load_raw_scores(path: Path, records) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    data = np.load(path)
    raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rec in records:
        raw_preds[rec.image_id] = (
            data[f"{rec.image_id}__boxes"],
            data[f"{rec.image_id}__scores"],
        )
    return raw_preds


def _strip_arrays(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k not in ("precision", "recall", "scores")}


def main() -> None:
    args = parse_args()
    cache_dir = args.results_dir / "part41" / "cache"
    ckpt_path = args.checkpoint or (args.results_dir / "part42" / "best_detector.pt")
    out_dir = args.results_dir / "part43"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    test_records, test_props, part41_cfg = load_proposal_cache(cache_dir, "test")
    num_proposals = args.num_proposals if args.num_proposals > 0 else int(part41_cfg["num_proposals"])
    gt_by_id = {rec.image_id: rec.boxes for rec in test_records}

    raw_cache_path = out_dir / "test_raw_predictions.npz"
    if args.reuse_raw_scores and raw_cache_path.is_file():
        print(f"[4.3] Loading cached raw test scores from {raw_cache_path} ...")
        raw_preds_by_id = _load_raw_scores(raw_cache_path, test_records)
        ckpt_meta = {"checkpoint": str(ckpt_path)}
    else:
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Run Part 4.2 first (python -m src.run_part42)."
            )
        print(f"[4.3] Loading checkpoint from {ckpt_path} on {device} ...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = ProposalClassifier(
            backbone_name=ckpt["backbone"],
            num_classes=ckpt["num_classes"],
            pretrained=False,
            dropout=ckpt.get("dropout", 0.2),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        raw_preds_by_id = score_proposals_for_split(
            model=model,
            records=test_records,
            proposals_by_id=test_props,
            num_proposals=num_proposals,
            image_size=int(ckpt.get("image_size", config.DEFAULT_IMAGE_SIZE)),
            context_pad=int(ckpt.get("context_pad", config.DEFAULT_CONTEXT_PAD)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )
        _save_raw_scores(raw_cache_path, raw_preds_by_id)
        ckpt_meta = {
            "checkpoint": str(ckpt_path),
            "backbone": ckpt["backbone"],
            "trained_epoch": int(ckpt["epoch"]),
        }

    # Task 1 & 3 (baseline): AP before NMS (filtered only at ap_score_thresh)
    filtered_before_nms = {
        img_id: (boxes[scores >= args.ap_score_thresh], scores[scores >= args.ap_score_thresh])
        for img_id, (boxes, scores) in raw_preds_by_id.items()
    }
    eval_before_nms = compute_average_precision(
        filtered_before_nms, gt_by_id, iou_threshold=args.eval_iou_thresh
    )

    # Task 2 & 3: Apply NMS and evaluate AP
    nms_preds_by_id = apply_nms_to_split(
        raw_preds_by_id,
        iou_threshold=args.nms_iou_thresh,
        score_threshold=args.ap_score_thresh,
    )
    eval_after_nms = compute_average_precision(
        nms_preds_by_id, gt_by_id, iou_threshold=args.eval_iou_thresh
    )
    multi_iou = compute_multi_iou_ap(nms_preds_by_id, gt_by_id)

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

    # Sensitivity sweep over NMS IoU thresholds for report discussion
    nms_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    if args.nms_iou_thresh not in nms_grid:
        nms_grid = sorted(nms_grid + [args.nms_iou_thresh])

    ablation_rows = []
    print("\n[4.3] NMS IoU Threshold Sensitivity Analysis:")
    print(f"  {'NMS IoU':>8s} | {'AP@0.50':>8s} | {'AP_11pt':>8s} | {'MaxRec':>8s} | {'Boxes/Img':>9s}")
    print("  " + "-" * 52)
    for thr in nms_grid:
        preds_thr = apply_nms_to_split(
            raw_preds_by_id, iou_threshold=thr, score_threshold=args.ap_score_thresh
        )
        ev = compute_average_precision(preds_thr, gt_by_id, iou_threshold=args.eval_iou_thresh)
        avg_boxes = ev["total_predictions"] / max(1, len(test_records))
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

    # Generate report figures
    plot_pr_curve(
        eval_after_nms=eval_after_nms,
        eval_before_nms=eval_before_nms,
        output_path=out_dir / "pr_curve.png",
        nms_iou_thresh=args.nms_iou_thresh,
    )
    plot_nms_ablation(ablation_rows, out_dir / "nms_ablation.png")
    visualize_nms_comparison(
        records=test_records,
        raw_preds_by_id=raw_preds_by_id,
        nms_preds_by_id=nms_preds_by_id,
        score_thresh=args.vis_score_thresh,
        output_path=out_dir / "nms_comparison.png",
        num_examples=min(3, len(test_records)),
        seed=args.seed,
    )
    visualize_test_detections(
        records=test_records,
        nms_preds_by_id=nms_preds_by_id,
        score_thresh=args.vis_score_thresh,
        eval_iou_thresh=args.eval_iou_thresh,
        output_path=out_dir / "test_detections.png",
        num_examples=min(6, len(test_records)),
        seed=args.seed,
    )

    summary = {
        "config": {
            **ckpt_meta,
            "num_proposals": num_proposals,
            "nms_iou_thresh": args.nms_iou_thresh,
            "ap_score_thresh": args.ap_score_thresh,
            "vis_score_thresh": args.vis_score_thresh,
            "eval_iou_thresh": args.eval_iou_thresh,
            "num_test_images": len(test_records),
        },
        "before_nms": _strip_arrays(eval_before_nms),
        "after_nms": _strip_arrays(eval_after_nms),
        "multi_iou_after_nms": multi_iou,
        "nms_ablation": ablation_rows,
    }
    with open(out_dir / "part43_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[4.3] Saved PR curve, NMS plots, test detections, and summary -> {out_dir}")


if __name__ == "__main__":
    main()
