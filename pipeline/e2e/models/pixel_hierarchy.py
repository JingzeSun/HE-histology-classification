"""True no-learned-vision baseline: flatten the image, classify with linear heads.

This is the honest floor below ResNet/ViT/Phikon. The image goes through
no learned filters — pixels are just reshaped to a vector and fed straight
into per-lineage / per-subtype Linear classifiers. If the learned-backbone
models can't beat this, something is wrong with the data or the eval.

Defaults:
    pool_size=0  → no pooling, full IMAGE_SIZE×IMAGE_SIZE×3 flatten
                   (at 224 that's 150,528 features).
    pool_size>0  → AdaptiveAvgPool2d(pool_size) first, then flatten
                   (a fixed non-learned downsample — still no params).

No projection layer (would be 22 GB at 224 input). Spatial / shape features
are concatenated after the flat-pixel vector the same way the other models
do, so all the existing eval knobs (auto-detect spatial_dim, soft routing,
flat-blend, etc.) still work.
"""
import torch
from torch import nn


def _make_spatial_encoder(spatial_in: int, spatial_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(spatial_in, 32),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(32, spatial_out),
        nn.ReLU(inplace=True),
    )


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


class HierarchicalPixelClassifier(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False,
                 spatial_dim: int = 0, spatial_emb_dim: int = 32, pool_size: int = 0,
                 image_size: int = 224):
        super().__init__()
        self.pool_size = int(pool_size)
        if self.pool_size > 0:
            self.pool = nn.AdaptiveAvgPool2d(self.pool_size)
            feat_hw = self.pool_size
        else:
            self.pool = nn.Identity()
            feat_hw = int(image_size)
        feature_dim = 3 * feat_hw * feat_hw

        self.spatial_dim = spatial_dim
        self.spatial_emb_dim = spatial_emb_dim if spatial_dim > 0 else 0
        if self.spatial_dim > 0:
            self.spatial_encoder = _make_spatial_encoder(spatial_dim, self.spatial_emb_dim)
        else:
            self.spatial_encoder = None
        head_in = feature_dim + self.spatial_emb_dim

        self.lineage_head = nn.Linear(head_in, num_lineages)
        self.subtype_heads = nn.ModuleDict(
            {
                f"lineage_{idx}": _make_subtype_head(head_in, count, mlp=mlp_head)
                for idx, count in enumerate(subtype_counts)
            }
        )
        self.flat_head = nn.Linear(head_in, sum(subtype_counts))
        self.aux_immune_stromal_head = nn.Linear(head_in, 2)
        self.aux_tumour_stromal_head = nn.Linear(head_in, 2)

    def forward(self, x, spatial=None):
        x = self.pool(x)
        features = torch.flatten(x, start_dim=1)
        if self.spatial_encoder is not None:
            if spatial is None:
                spatial = torch.zeros(features.size(0), self.spatial_dim,
                                      device=features.device, dtype=features.dtype)
            spatial_emb = self.spatial_encoder(spatial)
            features = torch.cat([features, spatial_emb], dim=1)
        lineage_logits = self.lineage_head(features)
        subtype_logits = {
            name: head(features)
            for name, head in self.subtype_heads.items()
        }
        return {
            "lineage": lineage_logits,
            "subtype_logits": subtype_logits,
            "flat_logits": self.flat_head(features),
            "aux_immune_stromal": self.aux_immune_stromal_head(features),
            "aux_tumour_stromal": self.aux_tumour_stromal_head(features),
        }
