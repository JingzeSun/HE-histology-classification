import torch
from torch import nn
import torchvision.models as models


# ------------------------------------------------------------
# Head Builders
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

class HierarchicalMobileNetV2(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False,
                 spatial_dim: int = 0, spatial_emb_dim: int = 32):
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

        self.spatial_dim = spatial_dim
        self.spatial_emb_dim = spatial_emb_dim if spatial_dim > 0 else 0
        if self.spatial_dim > 0:
            self.spatial_encoder = _make_spatial_encoder(spatial_dim, self.spatial_emb_dim)
        else:
            self.spatial_encoder = None
        head_in = hidden_dim + self.spatial_emb_dim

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
        x = self.features(x)
        x = self.pool(x).flatten(1)
        features = self.projection(x)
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
