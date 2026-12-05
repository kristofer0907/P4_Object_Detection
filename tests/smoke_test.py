"""Unit tests and full end-to-end synthetic smoke test for IDLCV Project 4."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import compute_iou_matrix
from src.evaluate_ap import compute_average_precision
from src.nms import non_max_suppression


def test_iou() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], dtype=np.float32)
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 3)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 50.0 / 150.0)
    assert np.isclose(iou[0, 2], 0.0)
    assert np.isclose(iou[1, 0], 0.0)
    print("[PASS] test_iou")


def test_nms() -> None:
    boxes = np.array(
        [
            [10, 10, 50, 50],   # high score box A
            [12, 12, 52, 52],   # heavy overlap with A -> should be suppressed
            [100, 100, 140, 140],  # separate box B -> kept
            [200, 200, 230, 230],  # below score threshold -> dropped
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.85, 0.78, 0.02], dtype=np.float32)
    kept_boxes, kept_scores, kept_idx = non_max_suppression(
        boxes, scores, iou_threshold=0.3, score_threshold=0.1
    )
    assert kept_idx.tolist() == [0, 2], f"Expected [0, 2], got {kept_idx.tolist()}"
    assert np.allclose(kept_scores, [0.92, 0.78])
    assert kept_boxes.shape == (2, 4)

    # Empty case
    kb, ks, ki = non_max_suppression(np.zeros((0, 4)), np.zeros((0,)))
    assert len(kb) == 0 and len(ks) == 0 and len(ki) == 0
    print("[PASS] test_nms")


def test_average_precision() -> None:
    gt = {
        "img1": np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32),
        "img2": np.array([[20, 20, 60, 60]], dtype=np.float32),
    }

    # Case 1: Perfect detections -> AP = 1.0
    perfect_preds = {
        "img1": (gt["img1"].copy(), np.array([0.95, 0.90], dtype=np.float32)),
        "img2": (gt["img2"].copy(), np.array([0.85], dtype=np.float32)),
    }
    res_perf = compute_average_precision(perfect_preds, gt, iou_threshold=0.5)
    assert np.isclose(res_perf["ap"], 1.0), f"Expected AP=1.0, got {res_perf['ap']}"
    assert np.isclose(res_perf["ap_11pt"], 1.0)

    # Case 2: Duplicate detection on img1 box 0 (must count as FP!)
    # Ranked predictions: TP(0.95), FP-dup(0.90), TP(0.85), TP(0.80)
    # Precisions: 1/1, 1/2, 2/3, 3/4; Recalls: 1/3, 1/3, 2/3, 3/3
    # Envelope: [1.0, 0.75, 0.75] over thirds -> AP = (1.0 + 0.75 + 0.75) / 3 = 5/6
    dup_preds = {
        "img1": (
            np.array([[10, 10, 50, 50], [11, 11, 51, 51], [100, 100, 140, 140]], dtype=np.float32),
            np.array([0.95, 0.90, 0.85], dtype=np.float32),
        ),
        "img2": (
            np.array([[20, 20, 60, 60]], dtype=np.float32),
            np.array([0.80], dtype=np.float32),
        ),
    }
    res_dup = compute_average_precision(dup_preds, gt, iou_threshold=0.5)
    assert res_dup["tp"] == 3 and res_dup["fp"] == 1
    assert np.isclose(res_dup["ap"], 5.0 / 6.0, atol=1e-6), f"Expected 5/6, got {res_dup['ap']}"
    print("[PASS] test_average_precision")


def _create_synthetic_dataset(root: Path) -> None:
    """Create a small synthetic PascalVOC Potholes dataset with splits.json."""
    img_dir = root / "images"
    ann_dir = root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    train_names = []
    test_names = []

    for idx in range(10):
        stem = f"potholes{idx}"
        w, h = 240, 180
        # Asphalt-like gray noisy background
        bg = rng.integers(140, 175, size=(h, w, 3), dtype=np.uint8)
        img = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Draw 1-2 dark high-contrast rectangular/oval "potholes" so Selective Search finds them easily
        n_boxes = 1 if idx % 2 == 0 else 2
        boxes = []
        for b in range(n_boxes):
            bw = int(rng.integers(45, 75))
            bh = int(rng.integers(35, 55))
            x1 = int(rng.integers(15, w - bw - 15))
            y1 = int(rng.integers(15, h - bh - 15))
            x2 = x1 + bw
            y2 = y1 + bh
            draw.rectangle([x1, y1, x2, y2], fill=(35, 30, 28), outline=(15, 15, 15), width=2)
            boxes.append((x1, y1, x2, y2))

        img.save(img_dir / f"{stem}.png")

        obj_xml = "\n".join(
            f"""  <object>
    <name>pothole</name>
    <bndbox>
      <xmin>{x1}</xmin>
      <ymin>{y1}</ymin>
      <xmax>{x2}</xmax>
      <ymax>{y2}</ymax>
    </bndbox>
  </object>"""
            for (x1, y1, x2, y2) in boxes
        )
        xml_content = f"""<annotation>
  <folder>images</folder>
  <filename>{stem}.png</filename>
  <size>
    <width>{w}</width>
    <height>{h}</height>
    <depth>3</depth>
  </size>
{obj_xml}
</annotation>
"""
        (ann_dir / f"{stem}.xml").write_text(xml_content, encoding="utf-8")

        # Mix .xml and .png entries to verify stem normalization
        if idx < 7:
            train_names.append(f"{stem}.xml" if idx % 2 == 0 else f"{stem}.png")
        else:
            test_names.append(f"{stem}.xml")

    (root / "splits.json").write_text(
        json.dumps({"train": train_names, "test": test_names}, indent=2),
        encoding="utf-8",
    )


def test_end_to_end_pipeline() -> None:
    with tempfile.TemporaryDirectory(prefix="pothole_smoke_") as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "potholes"
        results_dir = tmp_path / "results"
        _create_synthetic_dataset(data_dir)

        # Part 4.1
        subprocess.run(
            [
                sys.executable, "-m", "src.run_part41",
                "--data-dir", str(data_dir),
                "--results-dir", str(results_dir),
                "--ss-mode", "fast",
                "--ss-max-dim", "240",
                "--max-proposals", "300",
                "--num-proposals", "200",
                "--num-workers", "2",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        assert (results_dir / "part41" / "part41_summary.json").is_file()
        assert (results_dir / "part41" / "gt_examples.png").is_file()
        assert (results_dir / "part41" / "proposal_recall_vs_k.png").is_file()
        assert (results_dir / "part41" / "labeled_proposals_examples.png").is_file()
        assert (results_dir / "part41" / "cache" / "proposals_train.npz").is_file()

        # Part 4.2 (fast offline test with --no-pretrained and tiny image size)
        subprocess.run(
            [
                sys.executable, "-m", "src.run_part42",
                "--results-dir", str(results_dir),
                "--backbone", "resnet18",
                "--no-pretrained",
                "--image-size", "64",
                "--context-pad", "4",
                "--batch-size", "16",
                "--max-batches-per-epoch", "4",
                "--epochs", "2",
                "--freeze-epochs", "1",
                "--num-workers", "0",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        assert (results_dir / "part42" / "best_detector.pt").is_file()
        assert (results_dir / "part42" / "part42_summary.json").is_file()
        assert (results_dir / "part42" / "training_curves.png").is_file()
        assert (results_dir / "part42" / "val_confusion_matrix.png").is_file()

        # Part 4.3
        subprocess.run(
            [
                sys.executable, "-m", "src.run_part43",
                "--results-dir", str(results_dir),
                "--batch-size", "32",
                "--nms-iou-thresh", "0.3",
                "--ap-score-thresh", "0.05",
                "--vis-score-thresh", "0.5",
                "--num-workers", "0",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        assert (results_dir / "part43" / "part43_summary.json").is_file()
        assert (results_dir / "part43" / "pr_curve.png").is_file()
        assert (results_dir / "part43" / "nms_ablation.png").is_file()
        assert (results_dir / "part43" / "nms_comparison.png").is_file()
        assert (results_dir / "part43" / "test_detections.png").is_file()
        assert (results_dir / "part43" / "test_raw_predictions.npz").is_file()

        # Verify --reuse-raw-scores fast path
        subprocess.run(
            [
                sys.executable, "-m", "src.run_part43",
                "--results-dir", str(results_dir),
                "--reuse-raw-scores",
                "--nms-iou-thresh", "0.4",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    print("[PASS] test_end_to_end_pipeline")


if __name__ == "__main__":
    test_iou()
    test_nms()
    test_average_precision()
    test_end_to_end_pipeline()
    print("\nALL TESTS PASSED.")
