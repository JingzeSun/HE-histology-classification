"""Foundation-model backbone scaffold for hierarchical cell classification.

This module provides a wrapper that lets any pretrained vision encoder
(UNI, Phikon, CTransPath, Virchow, H-optimus-0, ImageNet ViT, etc.) be
used as the feature extractor. It does NOT bundle the model weights —
you load the encoder yourself and pass it in.

Why use this:
    Pathology-specific foundation models trained via SSL on millions of
    H&E patches typically produce embeddings that separate cell types
    much better than ImageNet-pretrained ViT. This is especially
    valuable for distinguishing morphologically similar classes like
    Immune-vs-Stromal where ImageNet features are weak.

Quick-start (UNI example):
    Step 1 — download weights from Hugging Face (requires gated access)::

        huggingface-cli login
        huggingface-cli download MahmoodLab/UNI \\
            --local-dir ./pretrained/uni \\
            --local-dir-use-symlinks False

    Step 2 — load encoder in your training script::

        import timm
        encoder = timm.create_model("vit_large_patch16_224",
                                    pretrained=False,
                                    init_values=1e-5,
                                    num_classes=0,        # remove head
                                    dynamic_img_size=True)
        sd = torch.load("./pretrained/uni/pytorch_model.bin", map_location="cpu")
        encoder.load_state_dict(sd, strict=True)

    Step 3 — wrap with this class::

        from models.foundation_hierarchy import HierarchicalFoundationModel
        model = HierarchicalFoundationModel(
            encoder=encoder,
            feature_dim=1024,        # UNI = 1024, Phikon = 768
            num_lineages=3,
            subtype_counts=[4, 5, 5],
            mlp_head=False,
            spatial_dim=5,           # if --use-spatial-features
            freeze_backbone=True,    # frozen: fast linear-probe-style; False: full fine-tune
        )

The CLI hook is `--model foundation --foundation-checkpoint PATH`.
The checkpoint loader logic for specific foundation models (UNI, Phikon, etc.)
must be implemented per-model in run_train.py because each has its own
naming/architecture quirks.
"""
import torch
from torch import nn


# ------------------------------------------------------------
# Head Builders
# ------------------------------------------------------------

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


def _make_classifier_head(in_dim: int, out_dim: int, mlp: bool,
                          mid_dim: int = 256, dropout: float = 0.2) -> nn.Module:
    """Step 4: shared builder for lineage / flat / aux heads."""
    if not mlp:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(
        nn.Linear(in_dim, mid_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(mid_dim, out_dim),
    )


def _make_projection(hidden_dim: int, depth: int = 1) -> nn.Module:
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


def _make_spatial_encoder(spatial_in: int, spatial_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(spatial_in, 32),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Linear(32, spatial_out),
        nn.GELU(),
    )


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

class HierarchicalFoundationModel(nn.Module):
    """Wraps any feature-extracting backbone for hierarchical classification.

    The backbone is treated as a black-box `forward(x) -> (B, feature_dim)` module.
    """
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        num_lineages: int,
        subtype_counts: list,
        mlp_head: bool = False,
        spatial_dim: int = 0,
        spatial_emb_dim: int = 32,
        freeze_backbone: bool = True,
        head_style: str = "linear",
        projection_depth: int = 1,
        subtype_ood_class: bool = False,
        spatial_late_dim: int = 0,
        lineage_adapter_dim: int = 0,
    ):
        super().__init__()
        self.backbone = encoder
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
        self.freeze_backbone = freeze_backbone

        self.projection = _make_projection(feature_dim, depth=projection_depth)

        self.spatial_dim = spatial_dim
        self.spatial_emb_dim = spatial_emb_dim if spatial_dim > 0 else 0
        if self.spatial_dim > 0:
            self.spatial_encoder = _make_spatial_encoder(spatial_dim, self.spatial_emb_dim)
        else:
            self.spatial_encoder = None
        head_in = feature_dim + self.spatial_emb_dim

        cls_mlp = head_style == "mlp"
        self.subtype_ood_class = bool(subtype_ood_class)
        subtype_out_counts = [c + (1 if self.subtype_ood_class else 0) for c in subtype_counts]
        self.lineage_head = _make_classifier_head(head_in, num_lineages, mlp=cls_mlp)
        self.subtype_heads = nn.ModuleDict(
            {
                f"lineage_{idx}": _make_subtype_head(head_in, count, mlp=mlp_head)
                for idx, count in enumerate(subtype_out_counts)
            }
        )
        self.flat_head = _make_classifier_head(head_in, sum(subtype_counts), mlp=cls_mlp)
        self.aux_immune_stromal_head = _make_classifier_head(head_in, 2, mlp=cls_mlp, mid_dim=128)
        self.aux_tumour_stromal_head = _make_classifier_head(head_in, 2, mlp=cls_mlp, mid_dim=128)
        # Step 5: optional spatial-only late-fusion head.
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
        # Step 9: optional per-lineage adapter (residual MLP per lineage). See vit_hierarchy.py
        # for the rationale.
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
            for adapter in self.lineage_adapters.values():
                nn.init.zeros_(adapter[-1].weight)
                nn.init.zeros_(adapter[-1].bias)
        else:
            self.lineage_adapters = None

    def train(self, mode: bool = True):
        # Keep frozen backbone in eval mode regardless of model.train() call,
        # so BN/dropout statistics remain at pretraining values.
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x, spatial=None):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(x)
        else:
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
