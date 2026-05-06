import torch
from torch import nn
import torchvision.models as models


# ------------------------------------------------------------
# Head Builders
# ------------------------------------------------------------

def _make_spatial_encoder(spatial_in: int, spatial_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(spatial_in, 32),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Linear(32, spatial_out),
        nn.GELU(),
    )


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


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

class HierarchicalViT(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False,
                 spatial_dim: int = 0, spatial_emb_dim: int = 32):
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
        # Auxiliary binary Immune-vs-Stromal head (added in Step 3)
        self.aux_immune_stromal_head = nn.Linear(head_in, 2)
        # Auxiliary binary Tumour-vs-Stromal head (Plan H — addresses Myoepi → Tumour misrouting)
        self.aux_tumour_stromal_head = nn.Linear(head_in, 2)

    def forward(self, x, spatial=None):
        features = self.backbone(x)
        features = self.projection(features)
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
