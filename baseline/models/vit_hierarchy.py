import torch
from torch import nn
import torchvision.models as models


def _make_subtype_head(in_dim: int, num_classes: int, mlp: bool) -> nn.Module:
    """
    Build a per-lineage subtype head.
    mlp=False : single Linear layer (default)
    mlp=True  : deep MLP with GELU + Dropout
      - <=2 classes: dim -> 256 -> num_classes
      - >2  classes: dim -> 512 -> 256 -> num_classes
    """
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


class HierarchicalViT(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False):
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

        self.lineage_head = nn.Linear(hidden_dim, num_lineages)
        self.subtype_heads = nn.ModuleDict(
            {
                f"lineage_{idx}": _make_subtype_head(hidden_dim, count, mlp=mlp_head)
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
