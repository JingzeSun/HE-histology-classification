"""Flat 14-class ViT-B/16 — drop-in counterpart to baseline.HierarchicalViT but with
a single Linear head over 14 classes (no lineage-then-subtype split).
"""
from torch import nn
import torchvision.models as models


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


class FlatViT(nn.Module):
    def __init__(self, num_classes: int = 14, mlp_head: bool = False):
        super().__init__()
        backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.hidden_dim
        backbone.heads = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.classifier = _make_head(hidden_dim, num_classes, mlp=mlp_head)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return self.classifier(feat)
