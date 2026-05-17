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
    ckpt_path: Path                # primary local path (HF cache layout)
    label: str = ""
    ckpt_path_alternatives: Tuple[Path, ...] = ()   # extra local paths to try
                                                     # before falling back to HF.
                                                     # E.g. server-side training-output
                                                     # locations that don't match the
                                                     # HF cache subdir layout.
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

    def resolve_local_path(self) -> Optional[Path]:
        """First existing local path (primary or alternative). None if all miss."""
        if self.ckpt_path.exists():
            return self.ckpt_path
        for alt in self.ckpt_path_alternatives:
            if alt.exists():
                return alt
        return None

    @property
    def available(self) -> bool:
        return (self.resolve_local_path() is not None
                or bool(self.hf_repo and self.hf_filename))


MODEL_REGISTRY: List[ModelEntry] = [
    # Phikon v7 + EMA: deployment SOTA. Hierarchical e2e (lineage head + 3
    # subtype heads + flat aux + Imm-Str aux), soft routing, flat-blend 0.4,
    # 5-dim spatial features, LoRA r=8 on last 4 blocks, EMA decay 0.999.
    # Test (held-out, spatial split): hier_acc 0.6107, ECE 0.005, lineage
    # macro F1 0.6937 — best calibration of any deployed model, and ties
    # Virchow2/Stagewise on accuracy within noise (+0.1 pp over Virchow2).
    ModelEntry(
        pipeline="e2e",
        backbone="phikon",
        ckpt_path=SAVED_MODELS_ROOT / "phikon_v7_full_ema" / "best_checkpoint.pt",
        ckpt_path_alternatives=(
            # Server-side training output (matches the e2e --checkpoint-dir).
            SAVED_MODELS_ROOT / "e2e" / "phikon_v7_full" / "best_checkpoint.pt",
        ),
        label="e2e · Phikon v7 + EMA + spatial (deployment SOTA)",
        hf_repo="jsun0632/data3888-image-13",
        hf_filename="phikon_v7_full_ema/best_checkpoint.pt",
        routing="soft",
        flat_blend_weight=0.4,
    ),
    # Virchow2 v9: same e2e recipe as Phikon v7 (hierarchical heads + soft
    # routing + flat blend + Imm-Str aux head + EMA + spatial), only the
    # backbone is upgraded Phikon (768) → Virchow2 (1280) and the
    # immune-weight bumped 1.15 → 1.3 + best-criterion=hier_acc + batch=64.
    # Test (held-out, spatial split): hier_acc 0.6097, subtype macro F1 0.3202.
    # NOTE: Virchow2 base weights (paige-ai/Virchow2) are gated on HF; the app
    # will need either a local `pretrained/virchow2/` snapshot OR an
    # authenticated HF session with the license accepted.
    ModelEntry(
        pipeline="e2e",
        backbone="virchow2",
        ckpt_path=SAVED_MODELS_ROOT / "virchow2_v9" / "best_checkpoint.pt",
        ckpt_path_alternatives=(
            # Server-side training output dir from `--checkpoint-dir`.
            SAVED_MODELS_ROOT / "e2e" / "virchow2_v9_immune13_b64_hieracc" / "best_checkpoint.pt",
        ),
        label="e2e · Virchow2 v9 + EMA + spatial",
        hf_repo="Jsun0632/data3888-image-13",
        hf_filename="virchow2_v9/best_checkpoint.pt",
        routing="soft",
        flat_blend_weight=0.4,
    ),
    # Stagewise ResNet18 + 5-dim spatial features (our reproducible best,
    # hier acc 0.6084 on test). 4 wrapped checkpoints; resolve_ckpt pulls all
    # of them into the same local dir so load_stagewise_quartet's sibling glob
    # finds them.
    ModelEntry(
        pipeline="stagewise",
        backbone="resnet",
        ckpt_path=SAVED_MODELS_ROOT / "stagewise_spatial" / "l1_lineage" / "best_checkpoint.pt",
        label="stagewise · ResNet18 + spatial",
        hf_repo="jsun0632/data3888-image-13",
        hf_filename="stagewise_resnet_spatial/l1_lineage/best_checkpoint.pt",
        hf_aux_filenames=(
            "stagewise_resnet_spatial/l2_tumour/best_checkpoint.pt",
            "stagewise_resnet_spatial/l2_immune/best_checkpoint.pt",
            "stagewise_resnet_spatial/l2_stromal/best_checkpoint.pt",
        ),
    ),
    # flat v2: ViT-B/16 ImageNet, 13-class softmax. Single file on HF.
    ModelEntry(
        pipeline="flat",
        backbone="vit",
        ckpt_path=SAVED_MODELS_ROOT / "flat" / "vit_b128_v2_weights" / "best_checkpoint.pt",
        label="flat v2 · ViT-B/16",
        hf_repo="jsun0632/data3888-image-13",
        hf_filename="flat_vit_v2/best_checkpoint.pt",
    ),
]


def list_available_models() -> List[ModelEntry]:
    return [m for m in MODEL_REGISTRY if m.available]


def get_entry(pipeline: PipelineKind, backbone: BackboneKind) -> ModelEntry:
    for entry in MODEL_REGISTRY:
        if entry.pipeline == pipeline and entry.backbone == backbone:
            return entry
    raise KeyError(f"No registry entry for ({pipeline}, {backbone})")
