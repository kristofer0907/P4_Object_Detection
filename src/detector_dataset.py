"""Part 4.2: Cropped-proposal Dataset and class-balanced batch sampler."""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from . import config
from .dataset_utils import ImageRecord


def build_transforms(image_size: int = config.DEFAULT_IMAGE_SIZE, train: bool = True) -> transforms.Compose:
    """Build standard ImageNet transforms for proposal crops."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


def crop_proposal_region(
    image: Image.Image,
    box: np.ndarray,
    image_size: int = config.DEFAULT_IMAGE_SIZE,
    context_pad: int = config.DEFAULT_CONTEXT_PAD,
) -> Image.Image:
    """Crop a proposal box [x1, y1, x2, y2] with optional R-CNN context padding.

    Following Girshick et al. (R-CNN), `context_pad` specifies pixels of context
    in the warped `image_size x image_size` frame (e.g., 16px in a 224px crop),
    projected back to the original box dimensions before cropping.
    """
    img_w, img_h = image.size
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    if context_pad > 0 and (image_size - 2 * context_pad) > 0:
        pad_ratio = float(context_pad) / float(image_size - 2 * context_pad)
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio
        x1 -= pad_x
        y1 -= pad_y
        x2 += pad_x
        y2 += pad_y

    ix1 = max(0, min(img_w - 1, int(math.floor(x1))))
    iy1 = max(0, min(img_h - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(img_w, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(img_h, int(math.ceil(y2))))
    return image.crop((ix1, iy1, ix2, iy2))


class ProposalClassificationDataset(Dataset):
    """Dataset yielding cropped object proposals and binary labels (0=bg, 1=pothole)."""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        proposals_by_id: Dict[str, dict],
        transform: Optional[transforms.Compose] = None,
        image_size: int = config.DEFAULT_IMAGE_SIZE,
        context_pad: int = config.DEFAULT_CONTEXT_PAD,
        cache_images: bool = True,
        max_samples: int = 0,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.records = list(records)
        self.transform = transform or build_transforms(image_size=image_size, train=False)
        self.image_size = image_size
        self.context_pad = context_pad
        self.cache_images = cache_images

        self._image_cache: Dict[int, Image.Image] = {}
        if self.cache_images:
            for idx, rec in enumerate(self.records):
                with Image.open(rec.image_path) as img:
                    self._image_cache[idx] = img.convert("RGB")

        img_indices: List[np.ndarray] = []
        boxes_list: List[np.ndarray] = []
        labels_list: List[np.ndarray] = []

        for idx, rec in enumerate(self.records):
            entry = proposals_by_id[rec.image_id]
            labels = entry["labels"]
            keep = (labels == 0) | (labels == 1)
            if not np.any(keep):
                continue
            kept_boxes = entry["boxes"][keep].astype(np.float32)
            kept_labels = labels[keep].astype(np.int64)
            img_indices.append(np.full((len(kept_labels),), idx, dtype=np.int32))
            boxes_list.append(kept_boxes)
            labels_list.append(kept_labels)

        if boxes_list:
            self.image_indices = np.concatenate(img_indices, axis=0)
            self.boxes = np.concatenate(boxes_list, axis=0)
            self.labels = np.concatenate(labels_list, axis=0)
        else:
            self.image_indices = np.zeros((0,), dtype=np.int32)
            self.boxes = np.zeros((0, 4), dtype=np.float32)
            self.labels = np.zeros((0,), dtype=np.int64)

        # Optional deterministic subsampling (stratified to preserve class ratio)
        if max_samples > 0 and len(self.labels) > max_samples:
            rng = np.random.default_rng(seed)
            pos_idx = np.where(self.labels == 1)[0]
            neg_idx = np.where(self.labels == 0)[0]
            pos_ratio = len(pos_idx) / len(self.labels)
            n_pos = min(len(pos_idx), max(1, int(round(max_samples * pos_ratio))))
            n_neg = min(len(neg_idx), max_samples - n_pos)
            sel = np.concatenate(
                [
                    rng.choice(pos_idx, size=n_pos, replace=False),
                    rng.choice(neg_idx, size=n_neg, replace=False),
                ]
            )
            sel.sort()
            self.image_indices = self.image_indices[sel]
            self.boxes = self.boxes[sel]
            self.labels = self.labels[sel]

    def __len__(self) -> int:
        return len(self.labels)

    def _get_image(self, img_idx: int) -> Image.Image:
        if self.cache_images:
            return self._image_cache[img_idx]
        with Image.open(self.records[img_idx].image_path) as img:
            return img.convert("RGB")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_idx = int(self.image_indices[idx])
        box = self.boxes[idx]
        label = int(self.labels[idx])
        img = self._get_image(img_idx)
        crop = crop_proposal_region(
            img, box, image_size=self.image_size, context_pad=self.context_pad
        )
        tensor = self.transform(crop)
        return tensor, label


class SingleImageProposalDataset(Dataset):
    """Dataset of all proposals for one image, used for batched inference in Part 4.3."""

    def __init__(
        self,
        image: Image.Image,
        boxes: np.ndarray,
        transform: Optional[transforms.Compose] = None,
        image_size: int = config.DEFAULT_IMAGE_SIZE,
        context_pad: int = config.DEFAULT_CONTEXT_PAD,
    ) -> None:
        self.image = image.convert("RGB")
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.transform = transform or build_transforms(image_size=image_size, train=False)
        self.image_size = image_size
        self.context_pad = context_pad

    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        crop = crop_proposal_region(
            self.image,
            self.boxes[idx],
            image_size=self.image_size,
            context_pad=self.context_pad,
        )
        return self.transform(crop)


class BalancedBatchSampler(Sampler[List[int]]):
    """R-CNN style batch sampler enforcing a fixed positive/negative ratio per minibatch.

    Each minibatch of `batch_size` contains `n_pos = round(batch_size * pos_fraction)`
    positive (pothole) proposals and `n_neg = batch_size - n_pos` background proposals.
    This prevents background proposals (~95% of all proposals) from overwhelming gradients.
    """

    def __init__(
        self,
        labels: np.ndarray,
        batch_size: int = config.DEFAULT_BATCH_SIZE,
        pos_fraction: float = config.DEFAULT_POS_FRACTION,
        max_batches_per_epoch: int = 600,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        labels = np.asarray(labels, dtype=np.int64)
        self.pos_indices = np.where(labels == 1)[0]
        self.neg_indices = np.where(labels == 0)[0]
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise ValueError(
                f"BalancedBatchSampler requires both positive and negative proposals; "
                f"got pos={len(self.pos_indices)}, neg={len(self.neg_indices)}."
            )

        self.batch_size = int(batch_size)
        self.n_pos = max(1, min(self.batch_size - 1, int(round(self.batch_size * pos_fraction))))
        self.n_neg = self.batch_size - self.n_pos
        self.seed = int(seed)
        self._epoch = 0

        # By default, see ~1 full pass of all positive proposals per epoch (capped for speed)
        natural_batches = max(1, int(math.ceil(len(self.pos_indices) / self.n_pos)))
        if max_batches_per_epoch > 0:
            self.num_batches = min(natural_batches, int(max_batches_per_epoch))
        else:
            self.num_batches = natural_batches

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        total_pos_needed = self.num_batches * self.n_pos
        total_neg_needed = self.num_batches * self.n_neg

        pos_pool = self._draw_indices(self.pos_indices, total_pos_needed, rng)
        neg_pool = self._draw_indices(self.neg_indices, total_neg_needed, rng)

        for b in range(self.num_batches):
            p_slice = pos_pool[b * self.n_pos : (b + 1) * self.n_pos]
            n_slice = neg_pool[b * self.n_neg : (b + 1) * self.n_neg]
            batch = np.concatenate([p_slice, n_slice])
            rng.shuffle(batch)
            yield batch.tolist()

    @staticmethod
    def _draw_indices(pool: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `count` indices with minimal repetition by cycling shuffled permutations."""
        chunks: List[np.ndarray] = []
        remaining = count
        while remaining > 0:
            perm = rng.permutation(pool)
            if remaining >= len(perm):
                chunks.append(perm)
                remaining -= len(perm)
            else:
                chunks.append(perm[:remaining])
                remaining = 0
        return np.concatenate(chunks, axis=0)
