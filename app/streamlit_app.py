"""Entry point. Run from project root:
    python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.core.registry import MODEL_REGISTRY, list_available_models
from app.core.sidebar import render_sidebar
from app.core.style import apply_style


st.set_page_config(
    page_title="image-13",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_style()
render_sidebar()

st.title("Hierarchical Cell Classifier")

available = list_available_models()
total = len(MODEL_REGISTRY)

c1, c2, c3 = st.columns(3)
c1.metric("Lineages", "3")
c2.metric("Subtypes", "14")
c3.metric("Checkpoints", f"{len(available)} / {total}")

st.subheader("Models")
rows = [
    {
        "pipeline": m.pipeline,
        "backbone": m.backbone,
        "label": m.label,
        "available": "✓" if m.available else "—",
    }
    for m in MODEL_REGISTRY
]
st.dataframe(rows, use_container_width=True, hide_index=True)
