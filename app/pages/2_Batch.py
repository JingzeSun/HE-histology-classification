"""Batch inference. Layout only for now."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.core.sidebar import render_sidebar
from app.core.style import apply_style


st.set_page_config(page_title="Batch", layout="wide")
apply_style()
render_sidebar()
st.title("Batch")

st.file_uploader("Zip of images", type=["zip"], disabled=True)
st.caption("CSV columns: filename, pred_lineage, pred_subtype, confidence, top2_subtype, top2_prob, entropy")
