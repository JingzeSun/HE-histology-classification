"""Backbone builders for the stagewise pipeline.

The stagewise branch is Jianhao's ResNet18 transfer-learning pipeline.  ViT is
kept as an optional backbone for comparison with the shared E2E framework, but
the default is deliberately ResNet18.

For ResNet18 we return a plain torchvision ResNet object with its ``fc`` layer
replaced.  That keeps the state_dict keys identical to Jianhao's standalone
experiments (``conv1.weight``, ..., ``fc.weight``), so old ``best_model.pth``
files can be loaded without any key translation.
"""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tv_models


class StagewiseViT(nn.Module):
    """ViT-B/16 + projection + linear classifier, kept for ablation only."""

    def __init__(self, num_classes: int):
        super().__init__()
        backbone = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.hidden_dim
        backbone.heads = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        return self.classifier(self.projection(self.backbone(x)))

    @property
    def head_params(self):
        return list(self.projection.parameters()) + list(self.classifier.parameters())

    @property
    def backbone_params(self):
        return list(self.backbone.parameters())


def _make_resnet18(num_classes: int):
    model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Attach parameter groups expected by pipeline.stagewise.train while keeping
    # the model itself a plain torchvision ResNet for checkpoint compatibility.
    model.backbone_params = [p for name, p in model.named_parameters() if "fc" not in name]
    model.head_params = list(model.fc.parameters())
    return model


def create_stagewise_model(num_classes: int, backbone: str = "resnet") -> nn.Module:
    backbone = backbone.lower()
    if backbone == "resnet":
        return _make_resnet18(num_classes)
    if backbone == "vit":
        return StagewiseViT(num_classes=num_classes)
    raise ValueError(f"Unsupported stagewise backbone: {backbone}")
