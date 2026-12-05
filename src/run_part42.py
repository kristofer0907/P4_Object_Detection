"""CLI entrypoint for Project 4.2: Build & fine-tune proposal classifier CNN."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .detector_dataset import (
    BalancedBatchSampler,
    ProposalClassificationDataset,
    build_transforms,
)
from .model import SUPPORTED_BACKBONES, ProposalClassifier
from .proposals import load_proposal_cache
from .train_detector import (
    evaluate_classifier,
    plot_confusion_matrix,
    plot_training_curves,
    train_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project 4.2: Train and validate the R-CNN proposal classifier."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.DEFAULT_RESULTS_DIR,
        help="Base results directory (reads cache from <results-dir>/part41/cache).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        choices=SUPPORTED_BACKBONES,
        default=config.DEFAULT_BACKBONE,
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize CNN from scratch instead of ImageNet weights.",
    )
    parser.add_argument("--image-size", type=int, default=config.DEFAULT_IMAGE_SIZE)
    parser.add_argument("--context-pad", type=int, default=config.DEFAULT_CONTEXT_PAD)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--sampling",
        type=str,
        choices=["balanced", "weighted_loss", "uniform"],
        default="balanced",
        help="How to handle background/pothole class imbalance during training.",
    )
    parser.add_argument(
        "--pos-fraction",
        type=float,
        default=config.DEFAULT_POS_FRACTION,
        help="Fraction of positive (pothole) proposals per minibatch when --sampling=balanced.",
    )
    parser.add_argument(
        "--max-batches-per-epoch",
        type=int,
        default=600,
        help="Cap training batches per epoch (0 = uncapped).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=0,
        help="Optional cap on validation proposals evaluated per epoch (0 = all).",
    )
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--freeze-epochs", type=int, default=config.DEFAULT_FREEZE_EPOCHS)
    parser.add_argument("--lr-head", type=float, default=config.DEFAULT_LR_HEAD)
    parser.add_argument("--lr-backbone", type=float, default=config.DEFAULT_LR_BACKBONE)
    parser.add_argument("--weight-decay", type=float, default=config.DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-cache-images", action="store_true")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: 'auto', 'cuda', or 'cpu'.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    cache_dir = args.results_dir / "part41" / "cache"
    out_dir = args.results_dir / "part42"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[4.2] Device: {device} (AMP={use_amp}) | Backbone: {args.backbone} | Sampling: {args.sampling}")
    train_records, train_props, part41_cfg = load_proposal_cache(cache_dir, "train")
    val_records, val_props, _ = load_proposal_cache(cache_dir, "val")

    train_dataset = ProposalClassificationDataset(
        records=train_records,
        proposals_by_id=train_props,
        transform=build_transforms(image_size=args.image_size, train=True),
        image_size=args.image_size,
        context_pad=args.context_pad,
        cache_images=not args.no_cache_images,
        seed=args.seed,
    )
    val_dataset = ProposalClassificationDataset(
        records=val_records,
        proposals_by_id=val_props,
        transform=build_transforms(image_size=args.image_size, train=False),
        image_size=args.image_size,
        context_pad=args.context_pad,
        cache_images=not args.no_cache_images,
        max_samples=args.max_val_samples,
        seed=args.seed,
    )

    n_train_pos = int((train_dataset.labels == 1).sum())
    n_train_neg = int((train_dataset.labels == 0).sum())
    n_val_pos = int((val_dataset.labels == 1).sum())
    n_val_neg = int((val_dataset.labels == 0).sum())
    print(f"[4.2] Train proposals: total={len(train_dataset):,} (pos={n_train_pos:,}, neg={n_train_neg:,})")
    print(f"[4.2] Val proposals:   total={len(val_dataset):,} (pos={n_val_pos:,}, neg={n_val_neg:,})")

    pin_memory = device.type == "cuda"
    if args.sampling == "balanced":
        batch_sampler = BalancedBatchSampler(
            labels=train_dataset.labels,
            batch_size=args.batch_size,
            pos_fraction=args.pos_fraction,
            max_batches_per_epoch=args.max_batches_per_epoch,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        criterion = nn.CrossEntropyLoss()
        print(
            f"[4.2] BalancedBatchSampler: {len(batch_sampler)} batches/epoch "
            f"({batch_sampler.n_pos} pos + {batch_sampler.n_neg} neg per batch)"
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        if args.sampling == "weighted_loss":
            total = n_train_pos + n_train_neg
            w_neg = total / (2.0 * max(1, n_train_neg))
            w_pos = total / (2.0 * max(1, n_train_pos))
            class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            print(f"[4.2] Weighted CrossEntropyLoss: weights=[{w_neg:.3f}, {w_pos:.3f}]")
        else:
            criterion = nn.CrossEntropyLoss()

    val_criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = ProposalClassifier(
        backbone_name=args.backbone,
        num_classes=config.NUM_CLASSES,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.param_groups(lr_backbone=args.lr_backbone, lr_head=args.lr_head),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -1.0
    best_epoch = -1
    best_val_metrics = None
    history = []
    ckpt_path = out_dir / "best_detector.pt"

    for epoch in range(1, args.epochs + 1):
        # Optional head-only warmup for the first `freeze_epochs` epochs
        if args.freeze_epochs > 0 and epoch <= args.freeze_epochs:
            model.set_backbone_trainable(False)
            stage = "frozen-backbone"
        else:
            model.set_backbone_trainable(True)
            stage = "full-finetune"

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_amp=use_amp,
            scaler=scaler,
            epoch_label=f"Epoch {epoch}/{args.epochs} ({stage})",
        )
        scheduler.step()

        val_metrics, _, _ = evaluate_classifier(
            model=model,
            loader=val_loader,
            criterion=val_criterion,
            device=device,
            use_amp=use_amp,
            desc=f"Val {epoch}/{args.epochs}",
        )

        record = {
            "epoch": epoch,
            "stage": stage,
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "lr_head": float(optimizer.param_groups[1]["lr"]),
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d} | {stage:15s}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"bal_acc={val_metrics['balanced_accuracy']:.4f} "
            f"F1={val_metrics['pothole_f1']:.4f} (P={val_metrics['pothole_precision']:.4f}, "
            f"R={val_metrics['pothole_recall']:.4f})"
        )

        # Select best model by validation F1 (with balanced accuracy as tiebreaker)
        score = val_metrics["pothole_f1"] if val_metrics["pothole_f1"] > 0 else val_metrics["balanced_accuracy"] * 1e-3
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "num_classes": config.NUM_CLASSES,
                    "dropout": args.dropout,
                    "image_size": args.image_size,
                    "context_pad": args.context_pad,
                    "val_metrics": val_metrics,
                    "part41_config": part41_cfg,
                },
                ckpt_path,
            )

    print(f"\n[4.2] Best checkpoint saved at epoch {best_epoch} -> {ckpt_path}")
    if best_val_metrics is not None:
        print(
            f"[4.2] Best Validation Classification Metrics:\n"
            f"  Overall Accuracy:    {best_val_metrics['accuracy']:.4f}\n"
            f"  Balanced Accuracy:   {best_val_metrics['balanced_accuracy']:.4f}\n"
            f"  Background Accuracy: {best_val_metrics['background_accuracy']:.4f}\n"
            f"  Pothole Recall:      {best_val_metrics['pothole_recall']:.4f}\n"
            f"  Pothole Precision:   {best_val_metrics['pothole_precision']:.4f}\n"
            f"  Pothole F1:          {best_val_metrics['pothole_f1']:.4f}\n"
            f"  ROC-AUC / PR-AUC:    {best_val_metrics['roc_auc']:.4f} / {best_val_metrics['pr_auc']:.4f}"
        )
        plot_confusion_matrix(best_val_metrics["confusion_matrix"], out_dir / "val_confusion_matrix.png")

    plot_training_curves(history, out_dir / "training_curves.png")

    summary = {
        "config": {
            "backbone": args.backbone,
            "pretrained": not args.no_pretrained,
            "image_size": args.image_size,
            "context_pad": args.context_pad,
            "batch_size": args.batch_size,
            "sampling": args.sampling,
            "pos_fraction": args.pos_fraction,
            "max_batches_per_epoch": args.max_batches_per_epoch,
            "epochs": args.epochs,
            "freeze_epochs": args.freeze_epochs,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }
    with open(out_dir / "part42_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[4.2] Saved training curves, confusion matrix, and summary -> {out_dir}")


if __name__ == "__main__":
    main()
