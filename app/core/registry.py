"""All deployable models live here. Add a new entry when a checkpoint lands."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .config import SAVED_MODELS_ROOT
from .types import BackboneKind, PipelineKind


@dataclass(frozen=True)
class ModelEntry:
    pipeline: PipelineKind
    backbone: BackboneKind
    ckpt_path: Path                # local-first; HF used as fallback when missing
    label: str = ""
    hf_repo: Optional[str] = None       # e.g. "jsun0632/data3888-image-13"
    hf_filename: Optional[str] = None   # path inside the repo (the "entry" ckpt)
    hf_aux_filenames: Tuple[str, ...] = ()   # companion files for multi-ckpt
                                              # pipelines (e.g. stagewise L2s);
                                              # downloaded into the same local dir.

    # Inference-time knobs (per-checkpoint behaviour)
    routing: str = "hard"               # "soft" for phikon hierarchical
    flat_blend_weight: float = 0.0      # 0.4 for phikon EMA

    @property
    def key(self) -> Tuple[PipelineKind, BackboneKind]:
        return (self.pipeline, self.backbone)

    @property
    def available(self) -> bool:
        return self.ckpt_path.exists() or bool(self.hf_repo and self.hf_filename)


MODEL_REGISTRY: List[ModelEntry] = [
    ModelEntry(
        pipeline="e2e",
        backbone="phikon",
        ckpt_path=SAVED_MODELS_ROOT / "phikon_v7_full_ema" / "best_checkpoint.pt",
        label="e2e · Phikon v7 + EMA (image-only)",
        hf_repo="jsun0632/data3888-image-13",
        hf_filename="phikon_v7_full_ema/best_checkpoint.pt",
        routing="soft",
        flat_blend_weight=0.4,
    ),
    # Existing entries kept for completeness — these have no HF mirror yet,
    # so they stay "unavailable" until checkpoints land or you add hf_repo.
    ModelEntry(
        pipeline="e2e",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "_smoke_phase1_baseline" / "best_checkpoint.pt",
        label="e2e · ViT (smoke)",
    ),
    ModelEntry(
        pipeline="e2e",
        backbone="resnet",
        ckpt_path=SAVED_MODELS_ROOT / "resnet_hierarchical.pt",
        label="e2e · ResNet18",
    ),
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
    # Jianhao's stagewise (ResNet18, 4 ckpts in one dir, 13-class schema).
    # L1 path here is the lineage head; L2s are siblings with naming
    # `l2_{tumor,immune,stromal}_best_model.pth` (US spelling for tumor).
    # All 4 files mirror the same HF subfolder; resolve_ckpt pulls them
    # together so the sibling glob in load_stagewise_quartet keeps working.
    ModelEntry(
        pipeline="stagewise",
        backbone="resnet",
        ckpt_path=SAVED_MODELS_ROOT / "stagewise" / "l1_lineage_best_acc_model.pth",
        label="stagewise · ResNet18 (Jianhao)",
        hf_repo="jsun0632/data3888-image-13",
        hf_filename="stagewise_resnet/l1_lineage_best_acc_model.pth",
        hf_aux_filenames=(
            "stagewise_resnet/l2_tumor_best_model.pth",
            "stagewise_resnet/l2_immune_best_model.pth",
            "stagewise_resnet/l2_stromal_best_model.pth",
        ),
    ),
    # flat v2: ViT-B/16 ImageNet, 13-class softmax. Server path; not on HF
    # because the full training payload (optimizer + scheduler) is ~989 MB.
    ModelEntry(
        pipeline="flat",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "flat" / "vit_b128_v2_weights" / "best_checkpoint.pt",
        label="flat v2 · ViT-B/16",
    ),
]


def list_available_models() -> List[ModelEntry]:
    return [m for m in MODEL_REGISTRY if m.available]


def get_entry(pipeline: PipelineKind, backbone: BackboneKind) -> ModelEntry:
    for entry in MODEL_REGISTRY:
        if entry.pipeline == pipeline and entry.backbone == backbone:
            return entry
    raise KeyError(f"No registry entry for ({pipeline}, {backbone})")
