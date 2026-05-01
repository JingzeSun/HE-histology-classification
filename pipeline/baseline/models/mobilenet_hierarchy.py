import torch
from torch import nn
import torchvision.models as models


def _make_subtype_head(in_dim: int, num_classes: int, mlp: bool) -> nn.Module:
    if not mlp:
        return nn.Linear(in_dim, num_classes)
    if num_classes <= 2:
        return nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )
    return nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )


class HierarchicalMobileNetV2(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False):
        super().__init__()
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden_dim = backbone.classifier[1].in_features

        self.projection = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.lineage_head = nn.Linear(hidden_dim, num_lineages)
        self.subtype_heads = nn.ModuleDict(
            {
                f"lineage_{idx}": _make_subtype_head(hidden_dim, count, mlp=mlp_head)
                for idx, count in enumerate(subtype_counts)
            }
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        features = self.projection(x)
        lineage_logits = self.lineage_head(features)
        subtype_logits = {
            name: head(features)
            for name, head in self.subtype_heads.items()
        }
        return {
            "lineage": lineage_logits,
            "subtype_logits": subtype_logits,
        }
