"""Unit tests and synthetic end-to-end test for the integrated Project 4 pipeline."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import BalancedBatchSampler, crop
from evaluate import compute_average_precision
from label_proposals import label_image
from nms import compute_iou_one_to_many, non_max_suppression
from utils import get_splits, load_annotation


def test_crop_context_pad() -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    box = np.array([100.0, 50.0, 150.0, 100.0], dtype=np.float32)  # 50x50 box
    tight = crop(img, box, context_pad=0)
    padded = crop(img, box, context_pad=16)
    assert tight.size == (50, 50), f"Expected (50, 50), got {tight.size}"
    assert padded.size[0] > tight.size[0] and padded.size[1] > tight.size[1]
    print("[PASS] test_crop_context_pad")


def test_balanced_batch_sampler() -> None:
    targets = np.array([1] * 20 + [0] * 200, dtype=np.int64)
    sampler = BalancedBatchSampler(targets, batch_size=16, pos_fraction=0.25, seed=42)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    for b in batches:
        assert len(b) == 16
        assert int((targets[b] == 1).sum()) == 4
        assert int((targets[b] == 0).sum()) == 12
    print("[PASS] test_balanced_batch_sampler")


def test_nms() -> None:
    boxes = np.array(
        [
            [10, 10, 50, 50],
            [12, 12, 52, 52],
            [100, 100, 140, 140],
            [200, 200, 230, 230],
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

    kb, ks, ki = non_max_suppression(np.zeros((0, 4)), np.zeros((0,)))
    assert len(kb) == 0 and len(ks) == 0 and len(ki) == 0
    print("[PASS] test_nms")


def test_average_precision() -> None:
    gt = {
        "img1.png": np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32),
        "img2.png": np.array([[20, 20, 60, 60]], dtype=np.float32),
    }
    perfect_preds = {
        "img1.png": (gt["img1.png"].copy(), np.array([0.95, 0.90], dtype=np.float32)),
        "img2.png": (gt["img2.png"].copy(), np.array([0.85], dtype=np.float32)),
    }
    res_perf = compute_average_precision(perfect_preds, gt, iou_threshold=0.5)
    assert np.isclose(res_perf["ap"], 1.0)
    assert np.isclose(res_perf["ap_11pt"], 1.0)

    # Duplicate detection on img1 box 0 must count as FP -> AP = 5/6
    dup_preds = {
        "img1.png": (
            np.array([[10, 10, 50, 50], [11, 11, 51, 51], [100, 100, 140, 140]], dtype=np.float32),
            np.array([0.95, 0.90, 0.85], dtype=np.float32),
        ),
        "img2.png": (
            np.array([[20, 20, 60, 60]], dtype=np.float32),
            np.array([0.80], dtype=np.float32),
        ),
    }
    res_dup = compute_average_precision(dup_preds, gt, iou_threshold=0.5)
    assert res_dup["tp"] == 3 and res_dup["fp"] == 1
    assert np.isclose(res_dup["ap"], 5.0 / 6.0, atol=1e-6)
    assert np.isclose(compute_iou_one_to_many(np.array([0, 0, 10, 10]), np.array([[5, 0, 15, 10]]))[0], 1 / 3)
    print("[PASS] test_average_precision")


def test_end_to_end_train_and_evaluate() -> None:
    """Verify train.py -> evaluate.py on a synthetic dataset in main's exact pickle format."""
    with tempfile.TemporaryDirectory(prefix="p4_mix_test_") as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "potholes"
        img_dir = data_dir / "images"
        ann_dir = data_dir / "annotations"
        img_dir.mkdir(parents=True)
        ann_dir.mkdir(parents=True)

        rng = np.random.default_rng(7)
        proposals = {}

        # Create 20 synthetic images so 90/10 -> 80/20 split yields 14 train, 4 val, 2 test
        for idx in range(20):
            stem = f"potholes{idx:02d}"
            fn = f"{stem}.png"
            w, h = 240, 180
            bg = rng.integers(140, 175, size=(h, w, 3), dtype=np.uint8)
            img = Image.fromarray(bg, mode="RGB")
            draw = ImageDraw.Draw(img)

            gt_boxes = []
            for _ in range(2):
                bw, bh = int(rng.integers(40, 65)), int(rng.integers(30, 50))
                x1, y1 = int(rng.integers(15, w - bw - 15)), int(rng.integers(15, h - bh - 15))
                x2, y2 = x1 + bw, y1 + bh
                draw.rectangle([x1, y1, x2, y2], fill=(35, 30, 28), outline=(10, 10, 10), width=2)
                gt_boxes.append([x1, y1, x2, y2])
            img.save(img_dir / fn)

            objs = "\n".join(
                f"  <object><name>pothole</name><bndbox>"
                f"<xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
                f"</bndbox></object>"
                for x1, y1, x2, y2 in gt_boxes
            )
            (ann_dir / f"{stem}.xml").write_text(
                f"<annotation><filename>{fn}</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>\n{objs}\n</annotation>",
                encoding="utf-8",
            )

            # Build realistic proposal list: near-GT positives + random background boxes
            props = []
            for x1, y1, x2, y2 in gt_boxes:
                for _ in range(4):
                    jitter = rng.integers(-4, 5, size=4)
                    props.append([max(0, x1 + jitter[0]), max(0, y1 + jitter[1]), min(w, x2 + jitter[2]), min(h, y2 + jitter[3])])
            for _ in range(32):
                bw, bh = int(rng.integers(20, 60)), int(rng.integers(20, 50))
                x1, y1 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
                props.append([x1, y1, x1 + bw, y1 + bh])
            proposals[fn] = np.asarray(props, dtype=np.float32)

        proposals_path = tmp_path / "proposals.pkl"
        with open(proposals_path, "wb") as f:
            pickle.dump(proposals, f)

        # Build labels.pkl using main's exact get_splits() + label_image()
        train_xmls, val_xmls, test_xmls = get_splits(ann_dir=str(ann_dir))
        assert len(train_xmls) > 0 and len(val_xmls) > 0 and len(test_xmls) > 0
        labels_out = {}
        for split, xmls in (("train", train_xmls), ("val", val_xmls)):
            for xml in xmls:
                fn, gt = load_annotation(xml, ann_dir=str(ann_dir))
                props = proposals[fn]
                labs, best, _ = label_image(props, gt)
                labels_out[fn] = {"split": split, "boxes": props, "labels": labs, "iou": best, "gt": gt}
        labels_path = tmp_path / "labels.pkl"
        with open(labels_path, "wb") as f:
            pickle.dump(labels_out, f)

        out42 = tmp_path / "results" / "part42"
        out43 = tmp_path / "results" / "part43"

        # Part 4.2: train.py
        subprocess.run(
            [
                sys.executable, "train.py",
                "--labels-path", str(labels_path),
                "--data-dir", str(data_dir),
                "--output-dir", str(out42),
                "--backbone", "resnet18",
                "--no-pretrained",
                "--context-pad", "16",
                "--batch-size", "16",
                "--epochs", "2",
                "--freeze-epochs", "1",
                "--num-workers", "0",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        assert (out42 / "best_detector.pt").is_file()
        assert (out42 / "part42_summary.json").is_file()
        assert (out42 / "training_curves.png").is_file()
        assert (out42 / "val_confusion_matrix.png").is_file()

        # Part 4.3: evaluate.py
        subprocess.run(
            [
                sys.executable, "evaluate.py",
                "--proposals-path", str(proposals_path),
                "--checkpoint", str(out42 / "best_detector.pt"),
                "--data-dir", str(data_dir),
                "--output-dir", str(out43),
                "--num-proposals", "40",
                "--batch-size", "32",
                "--nms-iou-thresh", "0.3",
                "--num-workers", "0",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        assert (out43 / "part43_summary.json").is_file()
        assert (out43 / "test_raw_predictions.npz").is_file()
        assert (out43 / "pr_curve.png").is_file()
        assert (out43 / "nms_ablation.png").is_file()
        assert (out43 / "nms_comparison.png").is_file()
        assert (out43 / "test_detections.png").is_file()

        summary43 = json.loads((out43 / "part43_summary.json").read_text(encoding="utf-8"))
        assert summary43["config"]["context_pad"] == 16
        assert summary43["config"]["num_test_images"] == len(test_xmls)

        # Verify --reuse-raw-scores fast path
        subprocess.run(
            [
                sys.executable, "evaluate.py",
                "--proposals-path", str(proposals_path),
                "--checkpoint", str(out42 / "best_detector.pt"),
                "--data-dir", str(data_dir),
                "--output-dir", str(out43),
                "--reuse-raw-scores",
                "--nms-iou-thresh", "0.4",
                "--device", "cpu",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print("[PASS] test_end_to_end_train_and_evaluate")


if __name__ == "__main__":
    test_crop_context_pad()
    test_balanced_batch_sampler()
    test_nms()
    test_average_precision()
    test_end_to_end_train_and_evaluate()
    print("\nALL TESTS PASSED.")
