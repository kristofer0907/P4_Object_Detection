"""Dataset loading, PascalVOC XML parsing, train/val splitting, IoU, and visualization."""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


@dataclass
class ImageRecord:
    """Single image entry with its resolved paths and ground-truth boxes."""

    image_id: str
    image_path: str
    annotation_path: str
    width: int
    height: int
    boxes: np.ndarray  # shape (N, 4) float32 in [x1, y1, x2, y2]
    labels: List[str]

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "annotation_path": self.annotation_path,
            "width": int(self.width),
            "height": int(self.height),
            "boxes": self.boxes.tolist(),
            "labels": list(self.labels),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageRecord":
        boxes = np.asarray(d["boxes"], dtype=np.float32).reshape(-1, 4)
        return cls(
            image_id=d["image_id"],
            image_path=d["image_path"],
            annotation_path=d["annotation_path"],
            width=int(d["width"]),
            height=int(d["height"]),
            boxes=boxes,
            labels=list(d["labels"]),
        )


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes.

    Args:
        boxes_a: Array of shape (N, 4).
        boxes_b: Array of shape (M, 4).

    Returns:
        Array of shape (N, M) with IoU values in [0, 1].
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    iou = np.zeros_like(inter, dtype=np.float64)
    valid = union > 0.0
    iou[valid] = inter[valid] / union[valid]
    return iou


def _canonical_stem(entry: str) -> str:
    """Strip directory prefix and file extension from a splits.json entry."""
    return Path(entry.strip()).stem


def _resolve_annotation_path(data_dir: Path, stem: str) -> Path:
    candidates = [
        data_dir / "annotations" / f"{stem}.xml",
        data_dir / "Annotations" / f"{stem}.xml",
        data_dir / f"{stem}.xml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find XML annotation for '{stem}' under {data_dir}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def _resolve_image_path(
    data_dir: Path, stem: str, xml_filename: Optional[str] = None
) -> Path:
    candidates: List[Path] = []
    if xml_filename:
        fname = Path(xml_filename).name
        candidates.extend(
            [
                data_dir / "images" / fname,
                data_dir / "Images" / fname,
                data_dir / "JPEGImages" / fname,
                data_dir / fname,
            ]
        )
    for ext in IMAGE_EXTENSIONS:
        candidates.extend(
            [
                data_dir / "images" / f"{stem}{ext}",
                data_dir / "Images" / f"{stem}{ext}",
                data_dir / "JPEGImages" / f"{stem}{ext}",
                data_dir / f"{stem}{ext}",
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find image file for '{stem}' (xml filename={xml_filename}) under {data_dir}."
    )


def parse_voc_xml(xml_path: Path, data_dir: Path) -> ImageRecord:
    """Parse a PascalVOC-style XML annotation file into an ImageRecord."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    stem = xml_path.stem
    filename_el = root.find("filename")
    xml_filename = filename_el.text.strip() if filename_el is not None and filename_el.text else None
    image_path = _resolve_image_path(data_dir, stem, xml_filename)

    size_el = root.find("size")
    width = height = 0
    if size_el is not None:
        w_el = size_el.find("width")
        h_el = size_el.find("height")
        if w_el is not None and w_el.text:
            width = int(float(w_el.text))
        if h_el is not None and h_el.text:
            height = int(float(h_el.text))

    # Verify/fallback to actual image size on disk
    with Image.open(image_path) as img:
        actual_w, actual_h = img.size
    if width <= 0 or height <= 0 or (width != actual_w or height != actual_h):
        width, height = actual_w, actual_h

    boxes: List[List[float]] = []
    labels: List[str] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        label = name_el.text.strip().lower() if name_el is not None and name_el.text else "pothole"
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))

        # Clamp to image bounds and ensure valid ordering
        xmin = max(0.0, min(xmin, float(width)))
        xmax = max(0.0, min(xmax, float(width)))
        ymin = max(0.0, min(ymin, float(height)))
        ymax = max(0.0, min(ymax, float(height)))
        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(label)

    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return ImageRecord(
        image_id=stem,
        image_path=str(image_path),
        annotation_path=str(xml_path),
        width=width,
        height=height,
        boxes=boxes_arr,
        labels=labels,
    )


def load_potholes_splits(
    data_dir: Path | str,
    val_ratio: float = 0.2,
    seed: int = 42,
    test_ratio: float = 0.1,
) -> Dict[str, List[ImageRecord]]:
    """Load train, val, and test ImageRecords from the Potholes dataset.

    If `<data_dir>/splits.json` exists, reads `train`, `test` (and optional `val`)
    entries from it. Otherwise, discovers all `.xml` annotations under
    `<data_dir>/annotations/` and creates a deterministic split matching the
    course convention: 10% test (`random_state=42`), then `val_ratio` of the
    remaining trainval set (`random_state=seed`).
    """
    data_dir = Path(data_dir)
    splits_file = data_dir / "splits.json"

    def _parse_entries(entries: Sequence[str]) -> List[ImageRecord]:
        records: List[ImageRecord] = []
        seen = set()
        for entry in entries:
            stem = _canonical_stem(entry)
            if stem in seen:
                continue
            seen.add(stem)
            xml_path = _resolve_annotation_path(data_dir, stem)
            records.append(parse_voc_xml(xml_path, data_dir))
        return records

    if not splits_file.is_file():
        ann_dir = None
        for cand in (data_dir / "annotations", data_dir / "Annotations", data_dir):
            if cand.is_dir() and any(cand.glob("*.xml")):
                ann_dir = cand
                break
        if ann_dir is None:
            raise FileNotFoundError(
                f"Neither splits.json nor XML annotations were found under {data_dir}. "
                f"Pass --data-dir pointing to the Potholes dataset directory."
            )
        xml_names = sorted(p.name for p in ann_dir.glob("*.xml"))
        from sklearn.model_selection import train_test_split

        trainval_names, test_names = train_test_split(
            xml_names, test_size=test_ratio, random_state=42
        )
        train_names, val_names = train_test_split(
            trainval_names, test_size=val_ratio, random_state=seed
        )
        print(
            f"[dataset] splits.json not found in {data_dir}; "
            f"generated deterministic split from {len(xml_names)} XML files "
            f"(train={len(train_names)}, val={len(val_names)}, test={len(test_names)})."
        )
        return {
            "train": _parse_entries(train_names),
            "val": _parse_entries(val_names),
            "test": _parse_entries(test_names),
        }

    with open(splits_file, "r", encoding="utf-8") as f:
        raw_splits = json.load(f)

    if "train" not in raw_splits or "test" not in raw_splits:
        raise ValueError(
            f"splits.json must contain 'train' and 'test' keys; got {list(raw_splits.keys())}"
        )

    test_records = _parse_entries(raw_splits["test"])

    if "val" in raw_splits and raw_splits["val"]:
        train_records = _parse_entries(raw_splits["train"])
        val_records = _parse_entries(raw_splits["val"])
    else:
        all_train = _parse_entries(raw_splits["train"])
        # Sort by image_id first so split is independent of json ordering
        all_train = sorted(all_train, key=lambda r: r.image_id)
        rng = random.Random(seed)
        indices = list(range(len(all_train)))
        rng.shuffle(indices)
        n_val = max(1, int(round(len(all_train) * val_ratio)))
        val_idx = set(indices[:n_val])
        train_records = [r for i, r in enumerate(all_train) if i not in val_idx]
        val_records = [r for i, r in enumerate(all_train) if i in val_idx]

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def summarize_dataset(splits: Dict[str, List[ImageRecord]]) -> dict:
    """Compute summary statistics over all dataset splits."""
    summary: Dict[str, dict] = {}
    for split_name, records in splits.items():
        n_images = len(records)
        box_counts = [len(r.boxes) for r in records]
        widths = [r.width for r in records]
        heights = [r.height for r in records]
        box_widths: List[float] = []
        box_heights: List[float] = []
        rel_areas: List[float] = []
        for r in records:
            img_area = max(1.0, float(r.width * r.height))
            for b in r.boxes:
                bw = float(b[2] - b[0])
                bh = float(b[3] - b[1])
                box_widths.append(bw)
                box_heights.append(bh)
                rel_areas.append((bw * bh) / img_area)

        summary[split_name] = {
            "num_images": n_images,
            "num_gt_boxes": int(sum(box_counts)),
            "boxes_per_image": {
                "min": int(min(box_counts)) if box_counts else 0,
                "median": float(np.median(box_counts)) if box_counts else 0.0,
                "mean": float(np.mean(box_counts)) if box_counts else 0.0,
                "max": int(max(box_counts)) if box_counts else 0,
            },
            "image_width_range": [int(min(widths)), int(max(widths))] if widths else [0, 0],
            "image_height_range": [int(min(heights)), int(max(heights))] if heights else [0, 0],
            "mean_box_width_px": float(np.mean(box_widths)) if box_widths else 0.0,
            "mean_box_height_px": float(np.mean(box_heights)) if box_heights else 0.0,
            "median_relative_box_area": float(np.median(rel_areas)) if rel_areas else 0.0,
        }
    return summary


def visualize_gt_examples(
    records: Sequence[ImageRecord],
    output_path: Path | str,
    num_examples: int = 6,
    seed: int = 42,
) -> None:
    """Save a grid of example images overlaid with ground-truth bounding boxes."""
    if not records:
        return
    rng = random.Random(seed)
    # Prefer images with diverse box counts
    chosen = list(records)
    if len(chosen) > num_examples:
        chosen = rng.sample(chosen, num_examples)

    n = len(chosen)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, rec in zip(axes_flat, chosen):
        img = Image.open(rec.image_path).convert("RGB")
        ax.imshow(img)
        for box in rec.boxes:
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2.0,
                edgecolor="#00E676",
                facecolor="none",
            )
            ax.add_patch(rect)
        ax.set_title(
            f"{rec.image_id} ({rec.width}x{rec.height}, {len(rec.boxes)} GT)",
            fontsize=10,
        )
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
