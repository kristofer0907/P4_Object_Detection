"""Part 4.2: Training, validation classification evaluation, and diagnostic plots."""

from __future__ import annotations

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
from tqdm import tqdm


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

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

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
    """Evaluate proposal classification metrics on a DataLoader.

    Returns:
        metrics: dict containing loss, overall accuracy, balanced accuracy,
                 per-class accuracy, pothole precision/recall/F1, ROC-AUC, PR-AUC,
                 and confusion matrix counts.
        y_true: ground-truth proposal labels (0/1).
        y_prob: predicted probability of class 1 (pothole).
    """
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

    ax1.plot(epochs, train_loss, marker="o", label="Train Loss (balanced batch)")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss (full proposals)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", label="Train Acc (balanced)")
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
