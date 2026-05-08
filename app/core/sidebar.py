"""Shared sidebar. Every page calls render_sidebar()."""
from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from .registry import MODEL_REGISTRY, ModelEntry
from .types import BackboneKind, PipelineKind


@dataclass
class AppConfig:
    pipeline: PipelineKind
    backbone: BackboneKind
    use_mock: bool
    aux_fusion_on: bool
    aux_fusion_threshold: float
    use_spatial: bool

    @property
    def entry(self) -> ModelEntry:
        from .registry import get_entry
        return get_entry(self.pipeline, self.backbone)


def render_sidebar() -> AppConfig:
    st.sidebar.title("Config")

    pipelines = sorted({m.pipeline for m in MODEL_REGISTRY})
    pipeline = st.sidebar.selectbox("Pipeline", pipelines, index=pipelines.index("e2e") if "e2e" in pipelines else 0)

    # Show available backbones first, with a ✓/— marker — and default to the first available one.
    pipeline_entries = [m for m in MODEL_REGISTRY if m.pipeline == pipeline]
    pipeline_entries.sort(key=lambda m: (not m.available, m.backbone))
    backbones = [m.backbone for m in pipeline_entries]
    avail_map = {m.backbone: m.available for m in pipeline_entries}
    backbone = st.sidebar.selectbox(
        "Backbone",
        backbones,
        format_func=lambda b: f"{b} {'✓' if avail_map.get(b) else '—'}",
    )

    entry = next((m for m in MODEL_REGISTRY if m.pipeline == pipeline and m.backbone == backbone), None)
    if entry and not entry.available:
        st.sidebar.caption(f"Missing: `{entry.ckpt_path.name}` — using mock.")

    use_mock = st.sidebar.toggle("Mock", value=(entry is None or not entry.available))

    st.sidebar.divider()

    aux_fusion_on = st.sidebar.toggle("Aux fusion (Imm↔Str)", value=False)
    aux_fusion_threshold = st.sidebar.slider(
        "Threshold", 0.0, 0.30, 0.15, 0.01, disabled=not aux_fusion_on,
    )
    st.sidebar.caption(
        "Off in deployed Phikon (already 0.6118 acc without it). "
        "Try 0.10–0.15 to defer Imm/Str ties to the aux head; >0.20 hurts Endothelial."
    )
    use_spatial = st.sidebar.toggle("Spatial features", value=False)
    st.sidebar.caption(
        "On: extracts cell_id from filename, looks up 5-dim neighbourhood "
        "features in Data/metadata_code/cbr.csv, passes to phikon model "
        "(0.5878 → 0.6118 acc on test). Off: zero-vector fallback."
    )

    cfg = AppConfig(
        pipeline=pipeline,
        backbone=backbone,
        use_mock=use_mock,
        aux_fusion_on=aux_fusion_on,
        aux_fusion_threshold=aux_fusion_threshold,
        use_spatial=use_spatial,
    )
    st.session_state["app_config"] = cfg
    return cfg
