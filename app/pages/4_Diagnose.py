"""Wrong predictions and uncertain samples. Layout only for now."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.core.sidebar import render_sidebar
from app.core.style import apply_style


st.set_page_config(page_title="Diagnose", layout="wide")
apply_style()
render_sidebar()
st.title("Diagnose")

tab_errors, tab_uncertain = st.tabs(["Errors", "Uncertain"])
with tab_errors:
    st.caption("TODO: filter val predictions by true/pred class, show CAM for the worst cases.")
with tab_uncertain:
    st.caption("TODO: rank by entropy, show the top 50.")
