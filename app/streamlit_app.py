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

# Warm the three cold caches the Single-Image page touches:
#   1. cell_class_map()     — walks Data/<lineage>/ folders (~100k crops)
#   2. _centroid_lookup()   — parses cbr.csv + fits sklearn NearestNeighbors
#   3. load_spatial_lookup()— builds the 5-dim kNN spatial feature dict
#                              for ~168k cells (the slowest, ~13 s cold)
#
# All three are st.cache_resource / lru_cache so subsequent calls are
# free across pages in the same session. If we don't trigger them here,
# the first Single-Image prediction pays the combined ~19 s cost AFTER
# the 1 s spinner ends — the headline + confidence number show fast
# but the CAM overlay and right-side neighbour panel stall visibly.
# Spinner is shown so the cold-start delay reads as "preparing" rather
# than "frozen"; on subsequent reruns the caches hit instantly and the
# spinner flashes for sub-millisecond.
try:
    from app.core.model_loader import load_spatial_lookup
    from app.core.spatial_context import _centroid_lookup, cell_class_map
    with st.spinner("Preparing spatial context + feature caches (one-time, ~20 s)…"):
        _centroid_lookup()
        cell_class_map()
        load_spatial_lookup()
except Exception:
    # Pre-warm is best-effort; never block app boot on it.
    pass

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
