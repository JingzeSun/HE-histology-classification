"""StagewiseViT — ViT-B/16 backbone matching flat/e2e for fair comparison.

Architecture mirrors `flat/models/vit_flat.py` and
`pipeline/e2e/models/vit_hierarchy.py` so the three pipelines (flat, e2e,
stagewise) share the same backbone and projection head — the only difference
between them is the classification topology (single softmax vs lineage->subtype
chain vs hierarchical multi-head). This keeps the head-to-head comparison a
clean test of *architectural choice*, not backbone choice.

Used 4x in pipeline.stagewise.train (one per task: L1 + 3 L2 heads).
"""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tv_models


class StagewiseViT(nn.Module):
    """ViT-B/16 + LayerNorm-Linear-GELU projection + Linear classifier.

    The projection block is identical to the one in `FlatViT` and
    `HierarchicalViT`; this is what flat v2 and e2e v3 use, and it is the
    layer that picks up most of the dataset-specific signal during fine-tuning.
    """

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
        """Newly-initialised parameters (projection + classifier).

        Trained at HEAD_LR (1e-3) — these are the layers that carry the
        dataset-specific signal and need a larger LR than the pretrained
        backbone.
        """
        return list(self.projection.parameters()) + list(self.classifier.parameters())

    @property
    def backbone_params(self):
        """Pretrained ViT-B/16 body — trained at BACKBONE_LR (1e-4)."""
        return list(self.backbone.parameters())


def create_stagewise_model(num_classes: int) -> StagewiseViT:
    return StagewiseViT(num_classes=num_classes)
