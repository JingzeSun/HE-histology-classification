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

    backbones = sorted({m.backbone for m in MODEL_REGISTRY if m.pipeline == pipeline})
    backbone = st.sidebar.selectbox("Backbone", backbones)

    entry = next((m for m in MODEL_REGISTRY if m.pipeline == pipeline and m.backbone == backbone), None)
    if entry and not entry.available:
        st.sidebar.caption(f"Missing: `{entry.ckpt_path.name}` — using mock.")

    use_mock = st.sidebar.toggle("Mock", value=(entry is None or not entry.available))

    st.sidebar.divider()

    aux_fusion_on = st.sidebar.toggle("Aux fusion (Imm↔Str)", value=False)
    aux_fusion_threshold = st.sidebar.slider(
        "Threshold", 0.0, 0.5, 0.10, 0.01, disabled=not aux_fusion_on,
    )
    use_spatial = st.sidebar.toggle("Spatial features", value=False)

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
