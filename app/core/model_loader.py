"""Cached model loaders. Each checkpoint is loaded at most once per process.

Auto-detects architecture from the checkpoint state_dict, so registry entries
only need to point at a checkpoint (local or HF) — no need to remember
spatial_dim / lora_blocks / mlp_head per entry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import DEVICE, SAVED_MODELS_ROOT
from .registry import ModelEntry


# Use st.cache_resource when running under Streamlit; no-op otherwise.
try:
    import streamlit as st
    _cache = st.cache_resource(show_spinner="Loading model…")
except ImportError:
    def _cache(fn):
        return fn


# Where HF-pulled checkpoints get cached on disk
_HF_CACHE_DIR = SAVED_MODELS_ROOT / "_hf_cache"

# HF repo IDs for foundation-model encoder skeletons. The trained state_dict
# overrides these weights at load time, but the architecture skeleton has to
# come from somewhere.
_FOUNDATION_HF_IDS = {
    "phikon": "owkin/phikon",
    "uni": "MahmoodLab/UNI",
}


def _repo_dir(repo_id: str) -> Path:
    """Map "owkin/phikon" → <cache>/owkin--phikon (no slashes in dir name)."""
    return _HF_CACHE_DIR / repo_id.replace("/", "--")


@_cache
def resolve_ckpt(hf_repo: str | None, hf_filename: str | None, local_path_str: str) -> str:
    """Return a usable local path. Pull from HF if local file missing.

    Uses `local_dir` (not `cache_dir`) to avoid the Windows symlink
    permission requirement (WinError 1314). Files are copied flat into
    `saved_models/_hf_cache/<owner>--<repo>/`.
    """
    local = Path(local_path_str)
    if local.exists():
        return str(local)
    if hf_repo and hf_filename:
        from huggingface_hub import hf_hub_download
        target_dir = _repo_dir(hf_repo)
        target_dir.mkdir(parents=True, exist_ok=True)
        return hf_hub_download(
            repo_id=hf_repo,
            filename=hf_filename,
            local_dir=str(target_dir),
        )
    raise FileNotFoundError(
        f"No local file at {local} and no HF metadata on the registry entry."
    )


@_cache
def resolve_foundation_dir(foundation_name: str) -> str:
    """Snapshot-download the foundation encoder repo to a flat local dir.

    Returns an absolute local path. Using local_dir (instead of cache_dir's
    blobs+snapshots+symlinks layout) avoids the Windows symlink permission
    requirement and avoids transformers receiving a string with backslashes
    where it expects a repo id.
    """
    from huggingface_hub import snapshot_download
    repo_id = _FOUNDATION_HF_IDS[foundation_name]
    target_dir = _repo_dir(repo_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    return snapshot_download(repo_id=repo_id, local_dir=str(target_dir))


@_cache
def load_e2e_from_ckpt(ckpt_path_str: str) -> Any:
    """Build an e2e hierarchical model and load weights, auto-detecting arch.

    The arch knobs (head_style, projection_depth, lora_blocks, spatial_dim,
    foundation_name, ...) are inferred directly from the checkpoint's
    state_dict via helpers already used by the offline evaluator. This means
    the app doesn't need to track training flags per-checkpoint.
    """
    from pipeline.e2e.models import create_model
    from pipeline.e2e.run_evaluation import (
        _detect_spatial_dim_from_checkpoint,
        _extract_state_dict,
        _infer_arch_knobs_from_state_dict,
        _infer_foundation_name_from_state_dict,
        _infer_head_from_state_dict,
        _infer_model_from_state_dict,
        _load_eval_weights,
    )

    payload = torch.load(ckpt_path_str, map_location=DEVICE)
    state = _extract_state_dict(payload)

    backbone_model = _infer_model_from_state_dict(state)   # "foundation"/"vit"/"resnet"/"mobilenet"
    foundation_name = (
        _infer_foundation_name_from_state_dict(state)
        if backbone_model == "foundation"
        else None
    )
    arch = _infer_arch_knobs_from_state_dict(state)
    spatial_dim = _detect_spatial_dim_from_checkpoint(state) or 0
    # `_infer_head_from_state_dict` returns "linear"/"mlp" for subtype heads.
    mlp_head = _infer_head_from_state_dict(state) == "mlp"

    foundation_checkpoint = (
        resolve_foundation_dir(foundation_name) if foundation_name else None
    )

    from .types import SUBTYPE_COUNTS

    model = create_model(
        model_name=backbone_model,
        foundation_name=foundation_name,
        foundation_checkpoint=foundation_checkpoint,
        num_lineages=3,
        subtype_counts=list(SUBTYPE_COUNTS),    # 13-class: [4, 4, 5]
        mlp_head=mlp_head,
        spatial_dim=spatial_dim,
        head_style=arch["head_style"],
        projection_depth=arch["projection_depth"],
        spatial_late_dim=arch["spatial_late_dim"],
        lineage_adapter_dim=arch["lineage_adapter_dim"],
    )

    # LoRA modules (if any) must be inserted before load_state_dict so the
    # checkpoint's lora_A/lora_B keys land on real parameters.
    if arch["lora_blocks"] > 0 and backbone_model == "foundation":
        from pipeline.e2e.models.lora import apply_lora_to_foundation
        apply_lora_to_foundation(
            model,
            n_blocks=arch["lora_blocks"],
            rank=arch["lora_rank"],
            alpha=16.0,    # training default; not stored in state_dict
        )

    _load_eval_weights(model, state, Path(ckpt_path_str))
    model.eval().to(DEVICE)
    return model


def load_for_entry(entry: ModelEntry):
    """Pick the right loader for this entry's pipeline."""
    if not entry.available:
        raise FileNotFoundError(f"Checkpoint missing: {entry.ckpt_path}")
    ckpt = resolve_ckpt(entry.hf_repo, entry.hf_filename, str(entry.ckpt_path))
    if entry.pipeline == "e2e":
        return load_e2e_from_ckpt(ckpt)
    raise NotImplementedError(f"Loader for {entry.pipeline} not implemented yet")
