"""Part 4.2 (tasks 1, 3, 4): Fine-tune proposal classifier CNN and evaluate on validation set.

Reads precomputed labels from `labels.pkl` via `dataset.make_loaders()` and saves the best
checkpoint, validation classification metrics, training curves, and confusion matrix under
`results/part42/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

from dataset import CROP_SIZE, make_loaders
from model import SUPPORTED_BACKBONES, ProposalClassifier
from utils import DATA_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project 4.2: Fine-tune and validate the R-CNN proposal classifier."
    )
    parser.add_argument("--labels-path", type=Path, default=Path("labels.pkl"))
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--output-dir", type=Path, default=Path("results/part42"))
    parser.add_argument(
        "--backbone",
        type=str,
        choices=SUPPORTED_BACKBONES,
        default="resnet18",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize CNN from scratch instead of ImageNet weights.",
    )
    parser.add_argument(
        "--context-pad",
        type=int,
        default=16,
        help="R-CNN context padding in warped 224x224 pixel space (0 = tight box crop).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--sampling",
        type=str,
        choices=["balanced", "weighted_loss", "uniform"],
        default="balanced",
        help="Class-imbalance strategy for training.",
    )
    parser.add_argument("--pos-fraction", type=float, default=0.25)
    parser.add_argument("--no-add-gt", action="store_true", help="Do not add GT boxes to train positives.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    epoch_label: str = "Train",
) -> dict:
    """Run one training epoch and return loss + batch classification accuracy."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in tqdm(loader, desc=epoch_label, leave=False, unit="batch"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += bs

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
        "samples": total_samples,
    }


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
    desc: str = "Val",
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate proposal classification metrics on the naturally imbalanced validation set."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, targets in tqdm(loader, desc=desc, leave=False, unit="batch"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast(device_type=device.type):
                logits = model(images)
                loss = criterion(logits, targets)
        else:
            logits = model(images)
            loss = criterion(logits, targets)

        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    y_prob = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0,), dtype=np.float32)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    overall_acc = float((y_pred == y_true).mean()) if len(y_true) > 0 else 0.0
    bg_acc = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    pothole_acc = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else overall_acc
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    metrics = {
        "loss": total_loss / max(1, total_samples),
        "accuracy": overall_acc,
        "balanced_accuracy": bal_acc,
        "background_accuracy": bg_acc,
        "pothole_recall": pothole_acc,
        "pothole_precision": prec,
        "pothole_f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "samples": int(total_samples),
        "positive_samples": int(tp + fn),
        "negative_samples": int(tn + fp),
    }
    return metrics, y_true, y_prob


def plot_training_curves(history: List[dict], output_path: Path | str) -> None:
    """Plot training/validation loss, accuracy, balanced accuracy, and F1 over epochs."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train"]["loss"] for h in history]
    val_loss = [h["val"]["loss"] for h in history]
    train_acc = [h["train"]["accuracy"] for h in history]
    val_acc = [h["val"]["accuracy"] for h in history]
    val_bal = [h["val"]["balanced_accuracy"] for h in history]
    val_f1 = [h["val"]["pothole_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss (full proposals)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", label="Train Acc")
    ax2.plot(epochs, val_acc, marker="s", label="Val Acc (overall)")
    ax2.plot(epochs, val_bal, marker="^", label="Val Balanced Acc")
    ax2.plot(epochs, val_f1, marker="d", label="Val Pothole F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Classification Metrics over Epochs")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm_dict: Dict[str, int], output_path: Path | str) -> None:
    """Plot raw and row-normalized confusion matrix for validation proposal classification."""
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]], dtype=np.int64)
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")

    classes = ["Background (0)", "Pothole (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Proposal Label")
    ax.set_title("Validation Proposal Classification Confusion Matrix")

    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = os.path.join(str(args.data_dir), "images")

    print(
        f"[4.2] Device: {device} (AMP={use_amp}) | Backbone: {args.backbone} | "
        f"Sampling: {args.sampling} | Context pad: {args.context_pad}px"
    )
    train_loader, val_loader = make_loaders(
        labels_path=str(args.labels_path),
        batch_size=args.batch_size,
        pos_fraction=args.pos_fraction,
        num_workers=args.num_workers,
        add_gt=not args.no_add_gt,
        seed=args.seed,
        context_pad=args.context_pad,
        sampling=args.sampling,
        img_dir=img_dir,
    )

    train_targets = train_loader.dataset.targets
    val_targets = val_loader.dataset.targets
    n_train_pos = int((train_targets == 1).sum())
    n_train_neg = int((train_targets == 0).sum())
    n_val_pos = int((val_targets == 1).sum())
    n_val_neg = int((val_targets == 0).sum())
    print(
        f"[4.2] Train proposals: {len(train_targets):,} "
        f"(pos={n_train_pos:,}, neg={n_train_neg:,}) -> {len(train_loader)} batches/epoch"
    )
    print(
        f"[4.2] Val proposals:   {len(val_targets):,} "
        f"(pos={n_val_pos:,}, neg={n_val_neg:,})"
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

    model = ProposalClassifier(
        backbone_name=args.backbone,
        num_classes=2,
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
    ckpt_path = args.output_dir / "best_detector.pt"

    for epoch in range(1, args.epochs + 1):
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

        history.append(
            {
                "epoch": epoch,
                "stage": stage,
                "lr_backbone": float(optimizer.param_groups[0]["lr"]),
                "lr_head": float(optimizer.param_groups[1]["lr"]),
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d} | {stage:15s}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"bal_acc={val_metrics['balanced_accuracy']:.4f} "
            f"F1={val_metrics['pothole_f1']:.4f} (P={val_metrics['pothole_precision']:.4f}, "
            f"R={val_metrics['pothole_recall']:.4f})"
        )

        score = (
            val_metrics["pothole_f1"]
            if val_metrics["pothole_f1"] > 0
            else val_metrics["balanced_accuracy"] * 1e-3
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "num_classes": 2,
                    "dropout": args.dropout,
                    "crop_size": CROP_SIZE,
                    "context_pad": args.context_pad,
                    "val_metrics": val_metrics,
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
        plot_confusion_matrix(best_val_metrics["confusion_matrix"], args.output_dir / "val_confusion_matrix.png")

    plot_training_curves(history, args.output_dir / "training_curves.png")

    summary = {
        "config": {
            "labels_path": str(args.labels_path),
            "backbone": args.backbone,
            "pretrained": not args.no_pretrained,
            "crop_size": CROP_SIZE,
            "context_pad": args.context_pad,
            "batch_size": args.batch_size,
            "sampling": args.sampling,
            "pos_fraction": args.pos_fraction,
            "add_gt": not args.no_add_gt,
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
    with open(args.output_dir / "part42_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[4.2] Saved training curves, confusion matrix, and summary -> {args.output_dir}")


if __name__ == "__main__":
    main()
