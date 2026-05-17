"""Flat 13-class ResNet18 baseline.

The optional spatial branch mirrors the stagewise ResNet18 spatial head so the
flat-vs-stagewise comparison can control for the same coordinate metadata.
"""
from typing import Optional

import torch
from torch import nn
import torchvision.models as models

SPATIAL_EMB_DIM = 32


def _make_head(in_dim: int, num_classes: int, mlp: bool) -> nn.Module:
    if not mlp:
        return nn.Linear(in_dim, num_classes)
    return nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )


class FlatResNet18(nn.Module):
    def __init__(self, num_classes: int = 13, mlp_head: bool = False,
                 spatial_dim: int = 0):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        if self.spatial_dim > 0:
            self.spatial_encoder = nn.Sequential(
                nn.Linear(self.spatial_dim, 32),
                nn.GELU(),
                nn.Dropout(p=0.2),
                nn.Linear(32, SPATIAL_EMB_DIM),
                nn.GELU(),
            )
        else:
            self.spatial_encoder = None
        head_in = hidden_dim + (SPATIAL_EMB_DIM if self.spatial_encoder is not None else 0)
        self.classifier = _make_head(head_in, num_classes, mlp=mlp_head)

    def forward(self, x, spatial: Optional[torch.Tensor] = None):
        feat = self.projection(self.backbone(x))
        if self.spatial_encoder is not None:
            if spatial is None:
                spatial = torch.zeros(x.size(0), self.spatial_dim,
                                      device=x.device, dtype=x.dtype)
            feat = torch.cat([feat, self.spatial_encoder(spatial)], dim=1)
        return self.classifier(feat)
