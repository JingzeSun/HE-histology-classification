"""Cached model loaders. Each checkpoint is loaded at most once per process."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import DEVICE
from .registry import ModelEntry


# Use st.cache_resource when running under Streamlit; no-op otherwise.
try:
    import streamlit as st
    _cache = st.cache_resource(show_spinner="Loading model…")
except ImportError:
    def _cache(fn):
        return fn


@_cache
def load_state_dict(ckpt_path_str: str) -> dict:
    """torch.load, cached by path string."""
    state = torch.load(ckpt_path_str, map_location=DEVICE)
    return state


@_cache
def load_e2e_model(ckpt_path_str: str, backbone: str, mlp_head: bool, spatial_dim: int) -> Any:
    """Build an e2e model and load its weights."""
    # Lazy import keeps app boot fast.
    from pipeline.e2e.models import create_model

    model = create_model(
        model_name=backbone,
        num_lineages=3,
        subtype_counts=[4, 5, 5],
        mlp_head=mlp_head,
        spatial_dim=spatial_dim,
    )
    state = torch.load(ckpt_path_str, map_location=DEVICE)
    sd = state.get("model_state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval().to(DEVICE)
    return model


def load_for_entry(entry: ModelEntry):
    """Pick the right loader for this entry's pipeline."""
    if not entry.available:
        raise FileNotFoundError(f"Checkpoint missing: {entry.ckpt_path}")
    if entry.pipeline == "e2e":
        return load_e2e_model(
            str(entry.ckpt_path),
            entry.backbone,
            entry.mlp_head,
            entry.spatial_dim,
        )
    raise NotImplementedError(f"Loader for {entry.pipeline} not implemented yet")
