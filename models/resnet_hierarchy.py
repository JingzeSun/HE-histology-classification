import torch
from torch import nn
import torchvision.models as models


class HierarchicalResNet18(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()  # Remove original fc

        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Dropout(p=0.3),  # Like teammate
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
        features = self.backbone(x)
        features = self.projection(features)
        lineage_logits = self.lineage_head(features)
        subtype_logits = {
            name: head(features)
            for name, head in self.subtype_heads.items()
        }
        return {
            "lineage": lineage_logits,
            "subtype_logits": subtype_logits,
        }