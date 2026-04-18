import torch
from torch import nn
import torchvision.models as models


class HierarchicalMobileNetV2(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list):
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
                f"lineage_{idx}": nn.Linear(hidden_dim, count)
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
