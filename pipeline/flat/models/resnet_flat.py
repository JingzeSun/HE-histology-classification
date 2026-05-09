"""Flat 14-class ResNet18 — drop-in counterpart to baseline.HierarchicalResNet18."""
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


class FlatResNet18(nn.Module):
    def __init__(self, num_classes: int = 14, mlp_head: bool = False):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = _make_head(hidden_dim, num_classes, mlp=mlp_head)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return self.classifier(feat)
