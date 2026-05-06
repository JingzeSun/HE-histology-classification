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


def _make_classifier_head(in_dim: int, out_dim: int, mlp: bool,
                          mid_dim: int = 256, dropout: float = 0.2) -> nn.Module:
    """Step 4: shared builder for lineage / flat / aux heads.

    mlp=False: single Linear (legacy / default).
    mlp=True : 2-layer MLP `Linear(in, mid) + GELU + Dropout + Linear(mid, out)`.
    """
    if not mlp:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(
        nn.Linear(in_dim, mid_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(mid_dim, out_dim),
    )


def _make_projection(hidden_dim: int, depth: int = 1) -> nn.Module:
    """Step 4: deeper shared projection. depth=1 matches the legacy `LN + Linear + GELU`."""
    if depth <= 1:
        return nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
    layers: list = [nn.LayerNorm(hidden_dim)]
    for _ in range(depth):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
    return nn.Sequential(*layers)


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

class HierarchicalViT(nn.Module):
    def __init__(self, num_lineages: int, subtype_counts: list, mlp_head: bool = False,
                 spatial_dim: int = 0, spatial_emb_dim: int = 32,
                 head_style: str = "linear", projection_depth: int = 1,
                 subtype_ood_class: bool = False, spatial_late_dim: int = 0,
                 lineage_adapter_dim: int = 0):
        super().__init__()
        backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.hidden_dim
        backbone.heads = nn.Identity()

        self.backbone = backbone
        self.projection = _make_projection(hidden_dim, depth=projection_depth)

        self.spatial_dim = spatial_dim
        self.spatial_emb_dim = spatial_emb_dim if spatial_dim > 0 else 0
        if self.spatial_dim > 0:
            self.spatial_encoder = _make_spatial_encoder(spatial_dim, self.spatial_emb_dim)
        else:
            self.spatial_encoder = None
        head_in = hidden_dim + self.spatial_emb_dim

        cls_mlp = head_style == "mlp"
        self.subtype_ood_class = bool(subtype_ood_class)
        # Step 3: when subtype_ood_class is True, each subtype head outputs K+1 logits
        # (the extra class is "not this lineage"). At inference, soft routing drops
        # the OOD column and renormalizes; hard routing also reads only the first K.
        subtype_out_counts = [c + (1 if self.subtype_ood_class else 0) for c in subtype_counts]
        self.lineage_head = _make_classifier_head(head_in, num_lineages, mlp=cls_mlp)
        self.subtype_heads = nn.ModuleDict(
            {
                f"lineage_{idx}": _make_subtype_head(head_in, count, mlp=mlp_head)
                for idx, count in enumerate(subtype_out_counts)
            }
        )
        self.flat_head = _make_classifier_head(head_in, sum(subtype_counts), mlp=cls_mlp)
        # Auxiliary binary Immune-vs-Stromal head
        self.aux_immune_stromal_head = _make_classifier_head(head_in, 2, mlp=cls_mlp, mid_dim=128)
        # Auxiliary binary Tumour-vs-Stromal head (Plan H)
        self.aux_tumour_stromal_head = _make_classifier_head(head_in, 2, mlp=cls_mlp, mid_dim=128)
        # Step 5: optional spatial-only late-fusion head. When spatial_late_dim > 0 it
        # consumes ONLY the spatial_emb (not the deep image feature) and outputs 13
        # flat-class logits to be blended with the image-driven probs at eval time.
        self.spatial_late_dim = int(spatial_late_dim)
        if self.spatial_late_dim > 0 and self.spatial_emb_dim > 0:
            self.spatial_late_head = nn.Sequential(
                nn.Linear(self.spatial_emb_dim, 64),
                nn.GELU(),
                nn.Dropout(p=0.2),
                nn.Linear(64, sum(subtype_counts)),
            )
        else:
            self.spatial_late_head = None
        # Step 9: optional per-lineage adapter. Each lineage gets its own residual MLP
        # that transforms the shared features into lineage-conditional features BEFORE
        # the subtype head. Distinct from Step 4 (MLP heads): step 4 expands head
        # capacity on identical features; the adapter makes the features themselves
        # different per lineage. Residual init (zero last Linear) means the adapter
        # is a no-op at start.
        self.lineage_adapter_dim = int(lineage_adapter_dim)
        if self.lineage_adapter_dim > 0:
            self.lineage_adapters = nn.ModuleDict({
                f"lineage_{i}": nn.Sequential(
                    nn.Linear(head_in, self.lineage_adapter_dim),
                    nn.GELU(),
                    nn.Dropout(p=0.2),
                    nn.Linear(self.lineage_adapter_dim, head_in),
                )
                for i in range(num_lineages)
            })
            # Zero-init the adapter's output Linear so initial behaviour matches no-adapter.
            for adapter in self.lineage_adapters.values():
                nn.init.zeros_(adapter[-1].weight)
                nn.init.zeros_(adapter[-1].bias)
        else:
            self.lineage_adapters = None

    def forward(self, x, spatial=None):
        features = self.backbone(x)
        features = self.projection(features)
        spatial_emb = None
        if self.spatial_encoder is not None:
            if spatial is None:
                spatial = torch.zeros(features.size(0), self.spatial_dim,
                                      device=features.device, dtype=features.dtype)
            spatial_emb = self.spatial_encoder(spatial)
            features = torch.cat([features, spatial_emb], dim=1)
        lineage_logits = self.lineage_head(features)
        if self.lineage_adapters is not None:
            subtype_logits = {
                name: head(features + self.lineage_adapters[name](features))
                for name, head in self.subtype_heads.items()
            }
        else:
            subtype_logits = {
                name: head(features)
                for name, head in self.subtype_heads.items()
            }
        out = {
            "lineage": lineage_logits,
            "subtype_logits": subtype_logits,
            "flat_logits": self.flat_head(features),
            "aux_immune_stromal": self.aux_immune_stromal_head(features),
            "aux_tumour_stromal": self.aux_tumour_stromal_head(features),
        }
        if self.spatial_late_head is not None and spatial_emb is not None:
            out["spatial_late_logits"] = self.spatial_late_head(spatial_emb)
        return out
