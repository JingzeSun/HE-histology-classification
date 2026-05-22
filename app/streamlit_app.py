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
from app.core.types import LINEAGES, NUM_SUBTYPES


st.set_page_config(
    page_title="image-13",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_style()
render_sidebar()

# Warm the two cold caches the canned-demo right-side panel needs:
#   1. _centroid_lookup()   — parses cbr.csv + fits sklearn NearestNeighbors
#   2. cell_class_map()     — walks Data/<lineage>/ folders (~100k crops)
#
# Both are st.cache_resource / lru_cache so subsequent calls are free
# across pages. Without this prewarm, the first canned prediction's
# right-side neighbour panel stalls ~6 s after the 1 s replay spinner.
#
# Note: load_spatial_lookup() (the 5-dim kNN feature dict, ~13 s cold)
# is intentionally NOT prewarmed here — it's only used by the real
# E2E / stagewise predictor when spatial features are on, never by the
# canned-demo replay path, so prewarming it would add 13 s to every
# session for zero demo benefit. It loads lazily on the first real
# prediction with spatial features enabled.
try:
    from app.core.spatial_context import _centroid_lookup, cell_class_map
    with st.spinner("Preparing spatial context cache (one-time, ~6 s)…"):
        _centroid_lookup()
        cell_class_map()
except Exception:
    # Pre-warm is best-effort; never block app boot on it.
    pass

st.title("Hierarchical Cell Classifier")

available = list_available_models()
total = len(MODEL_REGISTRY)

c1, c2, c3 = st.columns(3)
c1.metric("Lineages", str(len(LINEAGES)))
c2.metric("Subtypes", str(NUM_SUBTYPES))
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
