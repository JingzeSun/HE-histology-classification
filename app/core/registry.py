"""All deployable models live here. Add a new entry when a checkpoint lands."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .config import SAVED_MODELS_ROOT
from .types import BackboneKind, PipelineKind


@dataclass(frozen=True)
class ModelEntry:
    pipeline: PipelineKind
    backbone: BackboneKind
    ckpt_path: Path                # stagewise: this is the L1 ckpt; L2 ckpts found via siblings
    spatial_dim: int = 0
    mlp_head: bool = False
    label: str = ""                # name shown in the UI

    @property
    def key(self) -> Tuple[PipelineKind, BackboneKind]:
        return (self.pipeline, self.backbone)

    @property
    def available(self) -> bool:
        return self.ckpt_path.exists()


# Missing files are fine — the UI just marks them unavailable.
MODEL_REGISTRY: List[ModelEntry] = [
    ModelEntry(
        pipeline="e2e",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "_smoke_phase1_baseline" / "best_checkpoint.pt",
        spatial_dim=0,
        mlp_head=False,
        label="e2e · ViT (smoke)",
    ),
    ModelEntry(
        pipeline="e2e",
        backbone="resnet",
        ckpt_path=SAVED_MODELS_ROOT / "resnet_hierarchical.pt",
        spatial_dim=0,
        mlp_head=False,
        label="e2e · ResNet18",
    ),
    # Checkpoints below may not exist yet. That's fine.
    ModelEntry(
        pipeline="e2e",
        backbone="mobilenet",
        ckpt_path=SAVED_MODELS_ROOT / "mobilenet_hierarchical.pt",
        label="e2e · MobileNetV2",
    ),
    ModelEntry(
        pipeline="stagewise",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "stagewise_vit" / "l1_lineage" / "best_checkpoint.pt",
        label="stagewise · ViT",
    ),
    ModelEntry(
        pipeline="stagewise",
        backbone="resnet",
        ckpt_path=SAVED_MODELS_ROOT / "stagewise_resnet" / "l1_lineage" / "best_checkpoint.pt",
        label="stagewise · ResNet18",
    ),
    ModelEntry(
        pipeline="flat",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "flat_vit" / "best_checkpoint.pt",
        label="flat · ViT (legacy)",
    ),
]


def list_available_models() -> List[ModelEntry]:
    return [m for m in MODEL_REGISTRY if m.available]


def get_entry(pipeline: PipelineKind, backbone: BackboneKind) -> ModelEntry:
    for entry in MODEL_REGISTRY:
        if entry.pipeline == pipeline and entry.backbone == backbone:
            return entry
    raise KeyError(f"No registry entry for ({pipeline}, {backbone})")
