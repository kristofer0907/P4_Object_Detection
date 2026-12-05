"""CLI entrypoint for Project 4.1: Data exploration, proposal extraction, evaluation, and labeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config
from .dataset_utils import load_potholes_splits, summarize_dataset, visualize_gt_examples
from .proposals import (
    assign_proposal_labels,
    evaluate_proposals,
    extract_proposals_for_records,
    plot_proposal_recall_curves,
    save_proposal_cache,
    visualize_labeled_proposals,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project 4.1: Extract, evaluate, and label Selective Search proposals."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DEFAULT_DATA_DIR,
        help="Path to Potholes dataset directory containing splits.json, images/, annotations/.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.DEFAULT_RESULTS_DIR,
        help="Base output directory (Part 4.1 writes to <results-dir>/part41).",
    )
    parser.add_argument("--val-ratio", type=float, default=config.DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument(
        "--ss-mode",
        type=str,
        choices=["fast", "quality"],
        default=config.DEFAULT_SS_MODE,
        help="OpenCV Selective Search mode.",
    )
    parser.add_argument(
        "--ss-max-dim",
        type=int,
        default=config.DEFAULT_SS_MAX_DIM,
        help="Resize longest image side to this value before Selective Search (0 = no resize).",
    )
    parser.add_argument(
        "--min-box-size",
        type=int,
        default=config.DEFAULT_MIN_BOX_SIZE,
        help="Minimum proposal width/height in original image pixels.",
    )
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=config.DEFAULT_MAX_PROPOSALS,
        help="Maximum proposals to extract and cache per image.",
    )
    parser.add_argument(
        "--num-proposals",
        type=int,
        default=config.DEFAULT_NUM_PROPOSALS,
        help="Selected top-K proposals used for labeling (Part 4.2) and inference (Part 4.3).",
    )
    parser.add_argument("--pos-iou-thresh", type=float, default=config.DEFAULT_POS_IOU_THRESH)
    parser.add_argument("--neg-iou-low", type=float, default=config.DEFAULT_NEG_IOU_LOW)
    parser.add_argument("--neg-iou-high", type=float, default=config.DEFAULT_NEG_IOU_HIGH)
    parser.add_argument(
        "--no-include-gt-train",
        action="store_true",
        help="Disable adding ground-truth boxes to the training proposal pool.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.results_dir / "part41"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[4.1] Loading dataset from {args.data_dir} ...")
    splits = load_potholes_splits(
        data_dir=args.data_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    dataset_summary = summarize_dataset(splits)
    print("[4.1] Dataset summary:")
    for split_name, stats in dataset_summary.items():
        print(
            f"  - {split_name:5s}: {stats['num_images']:3d} images, "
            f"{stats['num_gt_boxes']:4d} GT potholes "
            f"(mean {stats['boxes_per_image']['mean']:.2f}/img)"
        )

    # Task 1: Visualize ground-truth examples
    gt_fig_path = out_dir / "gt_examples.png"
    visualize_gt_examples(splits["train"], gt_fig_path, num_examples=6, seed=args.seed)
    print(f"[4.1] Saved GT examples figure -> {gt_fig_path}")

    # Task 2: Extract proposals for all splits
    raw_proposals_splits = {}
    for split_name in ("train", "val", "test"):
        raw_proposals_splits[split_name] = extract_proposals_for_records(
            records=splits[split_name],
            mode=args.ss_mode,
            max_dim=args.ss_max_dim,
            min_box_size=args.min_box_size,
            max_proposals=args.max_proposals,
            num_workers=args.num_workers,
            desc=f"Selective Search ({split_name})",
        )

    # Task 3: Evaluate proposals on training set across K values
    k_values = [k for k in config.EVAL_K_VALUES if k <= args.max_proposals]
    if args.num_proposals not in k_values and args.num_proposals <= args.max_proposals:
        k_values = sorted(k_values + [args.num_proposals])

    train_eval = evaluate_proposals(
        records=splits["train"],
        proposals_by_id=raw_proposals_splits["train"],
        k_values=k_values,
        iou_thresholds=config.EVAL_IOU_THRESHOLDS,
    )
    print("\n[4.1] Proposal evaluation on TRAIN set:")
    print(f"  {'K':>6s} | {'Recall@0.50':>11s} | {'Recall@0.70':>11s} | {'MABO':>8s}")
    print("  " + "-" * 46)
    for k in k_values:
        row = train_eval["by_k"][str(k)]
        marker = "  <-- selected" if k == args.num_proposals else ""
        print(
            f"  {k:6d} | {row['recall@0.50']:11.4f} | "
            f"{row['recall@0.70']:11.4f} | {row['mabo']:8.4f}{marker}"
        )

    recall_fig_path = out_dir / "proposal_recall_vs_k.png"
    plot_proposal_recall_curves(train_eval, selected_k=args.num_proposals, output_path=recall_fig_path)
    print(f"[4.1] Saved recall/MABO curves -> {recall_fig_path}")

    # Task 4: Assign class/background labels to top-K proposals
    labeled_splits = {}
    labeling_stats = {}
    for split_name in ("train", "val", "test"):
        include_gt = (split_name == "train") and (not args.no_include_gt_train)
        labeled, stats = assign_proposal_labels(
            records=splits[split_name],
            proposals_by_id=raw_proposals_splits[split_name],
            num_proposals=args.num_proposals,
            pos_iou_thresh=args.pos_iou_thresh,
            neg_iou_low=args.neg_iou_low,
            neg_iou_high=args.neg_iou_high,
            include_gt=include_gt,
        )
        labeled_splits[split_name] = labeled
        labeling_stats[split_name] = stats
        print(
            f"[4.1] Labeled {split_name:5s}: pos={stats['positive_proposals']:6d}, "
            f"neg={stats['negative_proposals']:6d}, ignored={stats['ignored_proposals']:6d} "
            f"(pos frac={stats['positive_fraction_of_labeled']:.4f}, "
            f"neg:pos={stats['neg_to_pos_ratio']:.1f}:1)"
        )

    labeled_fig_path = out_dir / "labeled_proposals_examples.png"
    visualize_labeled_proposals(
        splits["train"], labeled_splits["train"], labeled_fig_path, num_examples=4, seed=args.seed
    )
    print(f"[4.1] Saved labeled proposals figure -> {labeled_fig_path}")

    # Save proposal cache for Part 4.2 and Part 4.3
    config_meta = {
        "data_dir": str(args.data_dir),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "ss_mode": args.ss_mode,
        "ss_max_dim": args.ss_max_dim,
        "min_box_size": args.min_box_size,
        "max_proposals": args.max_proposals,
        "num_proposals": args.num_proposals,
        "pos_iou_thresh": args.pos_iou_thresh,
        "neg_iou_low": args.neg_iou_low,
        "neg_iou_high": args.neg_iou_high,
        "include_gt_train": not args.no_include_gt_train,
    }
    save_proposal_cache(
        cache_dir=out_dir / "cache",
        splits=splits,
        labeled_splits=labeled_splits,
        raw_proposals_splits=raw_proposals_splits,
        config_meta=config_meta,
    )

    summary = {
        "config": config_meta,
        "dataset_summary": dataset_summary,
        "train_proposal_eval": train_eval,
        "labeling_stats": labeling_stats,
    }
    summary_path = out_dir / "part41_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[4.1] Saved summary & cache -> {out_dir}")


if __name__ == "__main__":
    main()
