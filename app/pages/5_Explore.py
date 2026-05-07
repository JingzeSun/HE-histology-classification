"""Browse the dataset, features, and training curves."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.core.config import DATA_ROOT
from app.core.sidebar import render_sidebar
from app.core.style import apply_style


st.set_page_config(page_title="Explore", layout="wide")
apply_style()
render_sidebar()
st.title("Explore")

tab_data, tab_features, tab_curves = st.tabs(["Data", "Features", "Curves"])

with tab_data:
    if not DATA_ROOT.exists():
        st.caption(f"`Data/` not found at {DATA_ROOT}.")
    else:
        classes = sorted(p.name for p in DATA_ROOT.iterdir() if p.is_dir() and p.name != "metadata_code")
        chosen = st.selectbox("Class", classes)
        if chosen:
            samples = list((DATA_ROOT / chosen).glob("*.png"))[:9]
            cols = st.columns(3)
            for i, p in enumerate(samples):
                cols[i % 3].image(str(p), caption=p.name, use_column_width=True)

with tab_features:
    st.caption("TODO: PCA / HOG scatter from `pca/pca_evaluation.py`.")

with tab_curves:
    st.caption("TODO: loss / acc / F1 curves from `training_history.json`.")
