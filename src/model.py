"""Part 4.2: Convolutional neural network classifier for object proposals (N+1 classes)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from torchvision import models

from . import config


SUPPORTED_BACKBONES = ("resnet18", "resnet50", "mobilenet_v3_small", "vgg16")


class ProposalClassifier(nn.Module):
    """Pretrained CNN backbone adapted for (N + 1)-class object proposal classification."""

    def __init__(
        self,
        backbone_name: str = config.DEFAULT_BACKBONE,
        num_classes: int = config.NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes

        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.net = net
            self.head = net.fc
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.net = net
            self.head = net.fc
        elif backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)
            self.net = net
            self.head = net.classifier
        elif backbone_name == "vgg16":
            weights = models.VGG16_Weights.DEFAULT if pretrained else None
            net = models.vgg16(weights=weights)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)
            self.net = net
            self.head = net.classifier
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Choose from {SUPPORTED_BACKBONES}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze backbone parameters while keeping the classification head trainable."""
        head_ids = {id(p) for p in self.head.parameters()}
        for p in self.net.parameters():
            if id(p) in head_ids:
                p.requires_grad = True
            else:
                p.requires_grad = trainable

    def param_groups(self, lr_backbone: float, lr_head: float) -> List[dict]:
        """Return parameter groups with separate learning rates for backbone and head."""
        head_ids = {id(p) for p in self.head.parameters()}
        backbone_params = [p for p in self.net.parameters() if id(p) not in head_ids]
        head_params = list(self.head.parameters())
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]
