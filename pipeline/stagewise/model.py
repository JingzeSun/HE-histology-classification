"""Backbone builders for the stagewise pipeline.

The stagewise branch is Jianhao's ResNet18 transfer-learning pipeline.  ViT is
kept as an optional backbone for comparison with the shared E2E framework, but
the default is deliberately ResNet18.

For ResNet18 (no spatial features), we return a plain torchvision ResNet object
with its ``fc`` layer replaced.  That keeps the state_dict keys identical to
Jianhao's standalone experiments (``conv1.weight``, ..., ``fc.weight``), so old
``best_model.pth`` files can be loaded without any key translation.

When spatial features are enabled (``spatial_dim > 0``), we wrap the resnet
backbone with a small spatial encoder + a fused linear classifier head. The
state_dict keys then become ``resnet.conv1.weight``, ..., ``spatial_encoder.*``,
``classifier.*``. e2e_test.py's auto-detection looks for ``resnet.`` prefix to
choose the right architecture.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models


SPATIAL_EMB_DIM = 32   # output dim of the spatial encoder; matches e2e
DEFAULT_LORA_RANK = 8
DEFAULT_LORA_ALPHA = 16.0
DEFAULT_LORA_BLOCKS = 4


class StagewiseViT(nn.Module):
    """ViT-B/16 + projection + linear classifier, kept for ablation only."""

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

    def forward(self, x, spatial=None):  # spatial unused; signature for uniform call site
        return self.classifier(self.projection(self.backbone(x)))

    @property
    def head_params(self):
        return list(self.projection.parameters()) + list(self.classifier.parameters())

    @property
    def backbone_params(self):
        return list(self.backbone.parameters())


class _ResNet18Spatial(nn.Module):
    """ResNet18 + 5-dim spatial encoder + fused linear classifier.

    Architecture:
        image (B,3,224,224) → resnet18 (no fc) → (B, 512)
        spatial (B, spatial_dim) → spatial_encoder → (B, 32)
        concat → classifier Linear(544, num_classes)

    head_params include the new classifier + spatial_encoder (trained at HEAD_LR).
    backbone_params are the resnet trunk only (trained at BACKBONE_LR).

    State_dict keys:
        resnet.conv1.weight, resnet.bn1.*, ..., resnet.layer4.*.bn2.*,
        spatial_encoder.0.weight, ..., classifier.weight, classifier.bias.
    """

    def __init__(self, num_classes: int, spatial_dim: int):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        self.resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        feature_dim = self.resnet.fc.in_features    # 512
        self.resnet.fc = nn.Identity()
        self.spatial_encoder = nn.Sequential(
            nn.Linear(self.spatial_dim, 32),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(32, SPATIAL_EMB_DIM),
            nn.GELU(),
        )
        self.classifier = nn.Linear(feature_dim + SPATIAL_EMB_DIM, num_classes)

    def forward(self, x: torch.Tensor, spatial: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.resnet(x)                   # (B, 512)
        if spatial is None:
            spatial = torch.zeros(x.size(0), self.spatial_dim,
                                  device=x.device, dtype=x.dtype)
        emb = self.spatial_encoder(spatial)     # (B, SPATIAL_EMB_DIM)
        fused = torch.cat([feat, emb], dim=1)
        return self.classifier(fused)

    @property
    def head_params(self):
        return (list(self.spatial_encoder.parameters())
                + list(self.classifier.parameters()))

    @property
    def backbone_params(self):
        return list(self.resnet.parameters())


class _ResNet18L1Aux(nn.Module):
    """L1 lineage classifier with an auxiliary Immune-vs-Stromal head.

    Both heads share the same trunk + (optional) spatial encoder. Designed
    only for the L1 task; L2 heads keep using `_ResNet18Spatial` /
    `_make_resnet18`.

    Architecture:
        image → resnet18 (no fc) → 512
        [optional] spatial → spatial_encoder → SPATIAL_EMB_DIM
        fused = concat → main classifier (3-class) + aux_imm_str (2-class)

    State_dict keys (with spatial):
        resnet.* / spatial_encoder.* / classifier.* / aux_imm_str.*

    forward returns the main 3-class logits by default to keep call sites
    uniform with non-aux models. Pass return_aux=True to also get the
    aux 2-class logits for inference-time fusion.
    """

    def __init__(self, num_classes: int = 3, spatial_dim: int = 0):
        super().__init__()
        if num_classes != 3:
            raise ValueError(
                f"_ResNet18L1Aux requires num_classes=3 (Immune/Stromal/Tumour); "
                f"got {num_classes}."
            )
        self.spatial_dim = int(spatial_dim)
        self.resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        if self.spatial_dim > 0:
            self.spatial_encoder = nn.Sequential(
                nn.Linear(self.spatial_dim, 32),
                nn.GELU(),
                nn.Dropout(p=0.2),
                nn.Linear(32, SPATIAL_EMB_DIM),
                nn.GELU(),
            )
            head_in = feature_dim + SPATIAL_EMB_DIM
        else:
            self.spatial_encoder = None
            head_in = feature_dim
        self.classifier = nn.Linear(head_in, num_classes)
        self.aux_imm_str = nn.Linear(head_in, 2)

    def _features(self, x: torch.Tensor, spatial: Optional[torch.Tensor]) -> torch.Tensor:
        feat = self.resnet(x)
        if self.spatial_encoder is None:
            return feat
        if spatial is None:
            spatial = torch.zeros(x.size(0), self.spatial_dim,
                                  device=x.device, dtype=x.dtype)
        return torch.cat([feat, self.spatial_encoder(spatial)], dim=1)

    def forward(self, x: torch.Tensor, spatial: Optional[torch.Tensor] = None,
                return_aux: bool = False):
        feat = self._features(x, spatial)
        main = self.classifier(feat)
        if return_aux:
            return main, self.aux_imm_str(feat)
        return main

    @property
    def head_params(self):
        params = (list(self.classifier.parameters())
                  + list(self.aux_imm_str.parameters()))
        if self.spatial_encoder is not None:
            params += list(self.spatial_encoder.parameters())
        return params

    @property
    def backbone_params(self):
        return list(self.resnet.parameters())


def _make_resnet18(num_classes: int):
    model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Attach parameter groups expected by pipeline.stagewise.train while keeping
    # the model itself a plain torchvision ResNet for checkpoint compatibility.
    model.backbone_params = [p for name, p in model.named_parameters() if "fc" not in name]
    model.head_params = list(model.fc.parameters())
    return model


class _PhikonStagewise(nn.Module):
    """Phikon ViT-B/16 backbone (frozen + LoRA on last N blocks) + optional
    spatial encoder + linear classifier + optional Imm-vs-Str aux head.

    Same forward signature as `_ResNet18Spatial` / `_ResNet18L1Aux`, so the
    train/eval loops are polymorphic across backbones.

    State_dict structure:
        backbone.hf.embeddings.*               # frozen
        backbone.hf.encoder.layer.{0..7}.*     # frozen
        backbone.hf.encoder.layer.{8..11}.attention.attention.{query,value}.base.*  # frozen
        backbone.hf.encoder.layer.{8..11}.attention.attention.{query,value}.lora_A/B  # trainable
        spatial_encoder.* / classifier.* / aux_imm_str.*  # trainable
    """

    def __init__(self, num_classes: int,
                 foundation_checkpoint: str,
                 spatial_dim: int = 0,
                 with_aux_imm_str: bool = False,
                 lora_blocks: int = DEFAULT_LORA_BLOCKS,
                 lora_rank: int = DEFAULT_LORA_RANK,
                 lora_alpha: float = DEFAULT_LORA_ALPHA):
        super().__init__()
        # Lazy imports keep model.py importable even when the e2e foundation
        # stack (transformers etc.) isn't installed.
        from pathlib import Path as _Path
        from pipeline.e2e.models.foundation_loader import load_foundation_encoder

        encoder, feature_dim = load_foundation_encoder("phikon", _Path(foundation_checkpoint))
        # Freeze whole encoder; LoRA reopens grad on the wrapped Linear deltas only.
        for p in encoder.parameters():
            p.requires_grad = False
        self.backbone = encoder
        self.freeze_backbone = True   # apply_lora_to_foundation will flip this
        self.feature_dim = int(feature_dim)
        self.spatial_dim = int(spatial_dim)
        self.lora_blocks = int(lora_blocks)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)

        if self.spatial_dim > 0:
            self.spatial_encoder = nn.Sequential(
                nn.Linear(self.spatial_dim, 32),
                nn.GELU(),
                nn.Dropout(p=0.2),
                nn.Linear(32, SPATIAL_EMB_DIM),
                nn.GELU(),
            )
            head_in = self.feature_dim + SPATIAL_EMB_DIM
        else:
            self.spatial_encoder = None
            head_in = self.feature_dim

        self.classifier = nn.Linear(head_in, num_classes)
        self.aux_imm_str = nn.Linear(head_in, 2) if with_aux_imm_str else None

        if self.lora_blocks > 0:
            from pipeline.e2e.models.lora import apply_lora_to_foundation
            apply_lora_to_foundation(
                self,
                n_blocks=self.lora_blocks,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
            )

    def _features(self, x: torch.Tensor, spatial: Optional[torch.Tensor]) -> torch.Tensor:
        # Backbone is wrapped in _PhikonWrap which expects pixel_values.
        # When freeze_backbone=True (no LoRA), avoid grad to save memory; with
        # LoRA enabled apply_lora_to_foundation flips that flag.
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.backbone(x)
        else:
            feat = self.backbone(x)
        if self.spatial_encoder is None:
            return feat
        if spatial is None:
            spatial = torch.zeros(x.size(0), self.spatial_dim,
                                  device=x.device, dtype=x.dtype)
        return torch.cat([feat, self.spatial_encoder(spatial)], dim=1)

    def forward(self, x: torch.Tensor, spatial: Optional[torch.Tensor] = None,
                return_aux: bool = False):
        feat = self._features(x, spatial)
        main = self.classifier(feat)
        if return_aux:
            if self.aux_imm_str is None:
                raise ValueError(
                    "return_aux=True but model was built without aux head."
                )
            return main, self.aux_imm_str(feat)
        return main

    @property
    def backbone_params(self):
        """LoRA adapters live inside the backbone but are the only params we
        train there. Returned at backbone_lr by the optimizer setup."""
        return [p for _, p in self.backbone.named_parameters() if p.requires_grad]

    @property
    def head_params(self):
        params = list(self.classifier.parameters())
        if self.spatial_encoder is not None:
            params += list(self.spatial_encoder.parameters())
        if self.aux_imm_str is not None:
            params += list(self.aux_imm_str.parameters())
        return params


def create_stagewise_model(num_classes: int,
                           backbone: str = "resnet",
                           spatial_dim: int = 0,
                           with_aux_imm_str: bool = False,
                           foundation_checkpoint: Optional[str] = None,
                           lora_blocks: int = DEFAULT_LORA_BLOCKS,
                           lora_rank: int = DEFAULT_LORA_RANK,
                           lora_alpha: float = DEFAULT_LORA_ALPHA) -> nn.Module:
    """Build a stagewise classifier.

    Args:
        num_classes: head output dim.
        backbone: "resnet" (Jianhao default), "vit" (ablation), or "phikon"
            (pathology SSL ViT-B/16 + LoRA).
        spatial_dim: 0 disables; >0 enables the spatial encoder branch.
            Implemented for resnet and phikon backbones; vit path ignores it.
        with_aux_imm_str: only meaningful for L1 (num_classes=3). Adds an
            auxiliary 2-class Immune-vs-Stromal head sharing the trunk.
        foundation_checkpoint: required when backbone="phikon". Path or HF
            repo id (e.g. "owkin/phikon" or local snapshot dir).
        lora_blocks / lora_rank / lora_alpha: phikon-only LoRA settings;
            applied to query+value Linear in the last n blocks.
    """
    backbone = backbone.lower()
    if backbone == "resnet":
        if with_aux_imm_str:
            return _ResNet18L1Aux(num_classes=num_classes, spatial_dim=spatial_dim)
        if spatial_dim and spatial_dim > 0:
            return _ResNet18Spatial(num_classes=num_classes, spatial_dim=spatial_dim)
        return _make_resnet18(num_classes)
    if backbone == "vit":
        return StagewiseViT(num_classes=num_classes)
    if backbone == "phikon":
        if not foundation_checkpoint:
            raise ValueError(
                "backbone='phikon' requires foundation_checkpoint (path to weights "
                "or HF repo id like 'owkin/phikon')."
            )
        return _PhikonStagewise(
            num_classes=num_classes,
            foundation_checkpoint=foundation_checkpoint,
            spatial_dim=spatial_dim,
            with_aux_imm_str=with_aux_imm_str,
            lora_blocks=lora_blocks,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
    raise ValueError(f"Unsupported stagewise backbone: {backbone}")
