"""StagewiseResNet18 — Jianhao's recipe.

A plain ResNet18 ImageNet-pretrained backbone with a single linear classifier
head replacing the original `fc`. No projection layer (unlike flat/FlatResNet18)
to stay byte-identical to Jianhao's `w5_SampleAnalysis/train.py` checkpoint
shape, so the trained weights are loadable without any state_dict surgery.

Used 4× in pipeline.stagewise.train (one per task: L1 + 3 L2 heads).
"""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tv_models


class StagewiseResNet18(nn.Module):
    """ResNet-18 + Linear classifier head. Faithful to Jianhao's recipe."""

    def __init__(self, num_classes: int):
        super().__init__()
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))

    @property
    def head_params(self):
        """Return parameters of the head only — for differential LR (head LR > backbone LR)."""
        return list(self.classifier.parameters())

    @property
    def backbone_params(self):
        return list(self.backbone.parameters())


def create_stagewise_model(num_classes: int) -> StagewiseResNet18:
    return StagewiseResNet18(num_classes=num_classes)
