"""4.2 task 2: dataset and dataloaders for classifying object proposals.

Each sample is one proposal crop, resized to 224x224 and normalised for an
ImageNet-pretrained CNN. Labels: 1 = pothole, 0 = background. Proposals labelled
-1 (ignored, 0.3 <= IoU < 0.5) are dropped.

Class imbalance (~1:36): every training batch has a fixed share of potholes
(default 25%), and the ground-truth boxes are added as extra positives.
Validation keeps the natural class distribution, so its accuracy is honest.

Usage (model/training):
    from dataset import make_loaders
    train_loader, val_loader = make_loaders("labels.pkl")
    for crops, labels in train_loader:    # (B,3,224,224) float32, (B,) int64
        ...

Usage (testing, 4.3): crop test proposals with crop() and preprocess them with
eval_transform, so they match what the network saw during training.

Run `python dataset.py` for sample counts, a batch check and grids of example crops.
"""
import math
import os
import pickle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from utils import IMG_DIR

CROP_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet statistics

train_transform = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_image(fn, img_dir=None):
    """Image as (H, W, 3) uint8 RGB. PIL, not cv2, so channels are RGB like ImageNet."""
    return np.asarray(Image.open(os.path.join(img_dir or IMG_DIR, fn)).convert("RGB"))


def crop(img, box, context_pad=0, crop_size=CROP_SIZE):
    """img: (H, W, 3) uint8, box: [x1, y1, x2, y2] in pixels -> PIL image of the box.

    When context_pad > 0, adds R-CNN-style context padding (e.g. 16 px in the warped
    224x224 frame, following Girshick et al., 2014) projected back to original pixel space.
    """
    h, w = img.shape[:2]
    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if context_pad > 0 and (crop_size - 2 * context_pad) > 0:
        pad_ratio = float(context_pad) / float(crop_size - 2 * context_pad)
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        bx1 -= bw * pad_ratio
        by1 -= bh * pad_ratio
        bx2 += bw * pad_ratio
        by2 += bh * pad_ratio

    x1 = min(max(int(math.floor(bx1)), 0), w - 1)
    y1 = min(max(int(math.floor(by1)), 0), h - 1)
    x2 = max(min(int(math.ceil(bx2)), w), x1 + 1)       # at least 1 px wide/high
    y2 = max(min(int(math.ceil(by2)), h), y1 + 1)
    return Image.fromarray(np.ascontiguousarray(img[y1:y2, x1:x2]))


class ProposalDataset(Dataset):
    """All labelled proposals of one split. Images are decoded once and kept in memory."""

    def __init__(self, labels, split, transform, add_gt=False, context_pad=0, img_dir=None):
        self.transform = transform
        self.context_pad = context_pad
        self.images = {}
        self.samples = []                                  # (filename, box, label)
        for fn, d in labels.items():
            if d["split"] != split:
                continue
            self.images[fn] = load_image(fn, img_dir=img_dir)
            keep = d["labels"] >= 0
            for box, lab in zip(d["boxes"][keep], d["labels"][keep]):
                self.samples.append((fn, box, int(lab)))
            if add_gt:                                     # GT boxes as extra positives
                for box in d["gt"]:
                    self.samples.append((fn, box, 1))
        self.targets = np.array([s[2] for s in self.samples])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        fn, box, lab = self.samples[i]
        return self.transform(crop(self.images[fn], box, context_pad=self.context_pad)), lab


class SingleImageProposalDataset(Dataset):
    """Dataset of all proposals for one image, used for batched inference in Part 4.3."""

    def __init__(self, img, boxes, transform=None, context_pad=0):
        self.img = img
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.transform = transform or eval_transform
        self.context_pad = context_pad

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, i):
        return self.transform(crop(self.img, self.boxes[i], context_pad=self.context_pad))


class BalancedBatchSampler(Sampler):
    """Each batch: round(batch_size * pos_fraction) potholes + random backgrounds.

    One epoch shows every positive once (the last batch is topped up with repeats),
    with a fresh random set of backgrounds each epoch.
    """

    def __init__(self, targets, batch_size=64, pos_fraction=0.25, seed=0):
        self.pos = np.flatnonzero(targets == 1)
        self.neg = np.flatnonzero(targets == 0)
        self.n_pos = max(1, round(batch_size * pos_fraction))
        self.n_neg = batch_size - self.n_pos
        self.num_batches = math.ceil(len(self.pos) / self.n_pos)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        pos = np.resize(self.rng.permutation(self.pos), self.num_batches * self.n_pos)
        n_neg_total = self.num_batches * self.n_neg
        neg = self.rng.choice(self.neg, n_neg_total, replace=n_neg_total > len(self.neg))
        for b in range(self.num_batches):
            batch = np.concatenate([pos[b * self.n_pos:(b + 1) * self.n_pos],
                                    neg[b * self.n_neg:(b + 1) * self.n_neg]])
            yield self.rng.permutation(batch).tolist()


def make_loaders(labels_path="labels.pkl", batch_size=64, pos_fraction=0.25,
                 num_workers=4, add_gt=True, seed=0, context_pad=0,
                 sampling="balanced", img_dir=None):
    """Returns (train_loader, val_loader)."""
    with open(labels_path, "rb") as f:
        labels = pickle.load(f)
    train_ds = ProposalDataset(
        labels, "train", train_transform, add_gt=add_gt,
        context_pad=context_pad, img_dir=img_dir,
    )
    val_ds = ProposalDataset(
        labels, "val", eval_transform,
        context_pad=context_pad, img_dir=img_dir,
    )
    pin = torch.cuda.is_available()
    if sampling == "balanced":
        train_loader = DataLoader(
            train_ds, num_workers=num_workers, pin_memory=pin,
            batch_sampler=BalancedBatchSampler(train_ds.targets, batch_size, pos_fraction, seed),
            persistent_workers=num_workers > 0)
    elif sampling in ("weighted_loss", "uniform"):
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin,
            persistent_workers=num_workers > 0)
    else:
        raise ValueError(f"Unsupported sampling mode '{sampling}'. Use 'balanced', 'weighted_loss', or 'uniform'.")
    val_loader = DataLoader(val_ds, batch_size=2 * batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader


if __name__ == "__main__":
    from torchvision.utils import save_image

    train_loader, val_loader = make_loaders(num_workers=0)
    for name, dl in (("train", train_loader), ("val", val_loader)):
        t = dl.dataset.targets
        print(f"{name}: {len(t)} samples ({int((t == 1).sum())} pothole, "
              f"{int((t == 0).sum())} background), {len(dl)} batches per epoch")

    x, y = next(iter(train_loader))
    print(f"train batch: crops {tuple(x.shape)} {x.dtype}, labels {tuple(y.shape)} {y.dtype}, "
          f"pothole share {y.float().mean():.2f}")

    # Grids of random validation crops (no augmentation) to check the labels by eye.
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    ds, rng = val_loader.dataset, np.random.default_rng(0)
    for lab, name in ((1, "pothole"), (0, "background")):
        idx = np.flatnonzero(ds.targets == lab)
        idx = rng.choice(idx, min(32, len(idx)), replace=False)
        save_image(torch.stack([ds[i][0] * std + mean for i in idx]), f"crops_{name}.png", nrow=8)
        print(f"saved crops_{name}.png")
