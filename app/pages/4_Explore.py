"""Browse the dataset and the committed PCA feature embeddings."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.express as px
import streamlit as st

from app.core.config import DATA_ROOT
from app.core.sidebar import render_sidebar
from app.core.style import apply_style

st.set_page_config(page_title="Explore", layout="wide")
apply_style()
render_sidebar()
st.title("Explore")

PCA_FEATURES = PROJECT_ROOT / "pca" / "features"

# Committed PCA coordinate sets: (label) -> features subdir.
# Only the immune lineage has both an ImageNet-ViT and a Phikon embedding.
FEATURE_SETS = {
    "Immune · ViT/ImageNet": "immune",
    "Immune · Phikon (pathology-pretrained)": "immune_phikon",
    "Stromal · ViT/ImageNet": "stromal",
    "Tumour · ViT/ImageNet": "tumour",
}

tab_data, tab_features = st.tabs(["Dataset", "Feature embeddings (PCA)"])

# ----------------------------------------------------------------- Dataset
with tab_data:
    if not DATA_ROOT.exists():
        st.caption(f"`Data/` not found at {DATA_ROOT}; the dataset browser "
                   "needs the course crops. The PCA tab works without it.")
    else:
        classes = sorted(p.name for p in DATA_ROOT.iterdir()
                         if p.is_dir() and p.name != "metadata_code")
        chosen = st.selectbox("Class", classes)
        if chosen:
            samples = list((DATA_ROOT / chosen).glob("*.png"))[:9]
            cols = st.columns(3)
            for i, p in enumerate(samples):
                cols[i % 3].image(str(p), caption=p.name, width="stretch")

# --------------------------------------------------------------- PCA tab
with tab_features:
    st.caption(
        "PCA of cell-crop embeddings on the immune / stromal / tumour subsets. "
        "The immune subtypes show essentially no cluster structure under either "
        "ImageNet-ViT or pathology-pretrained Phikon features — the visual basis "
        "of the modality ceiling discussed in the report.")

    choice = st.selectbox("Feature set", list(FEATURE_SETS))
    feat_dir = PCA_FEATURES / FEATURE_SETS[choice]
    coords_path = feat_dir / "cnn_pca_coords.npy"
    labels_path = feat_dir / "labels.npy"

    if not (coords_path.exists() and labels_path.exists()):
        st.warning(f"Committed coordinates not found under "
                   f"`{feat_dir.relative_to(PROJECT_ROOT)}`.")
    else:
        coords = np.load(coords_path)
        labels = np.load(labels_path, allow_pickle=True).astype(str)
        evr_path = feat_dir / "cnn_evr.npy"
        evr = np.load(evr_path) if evr_path.exists() else None

        fig = px.scatter(
            x=coords[:, 0], y=coords[:, 1], color=labels,
            labels={"x": "PC1", "y": "PC2", "color": "Subtype"},
            opacity=0.6, height=560,
        )
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, width="stretch")

        cols = st.columns(3)
        cols[0].metric("Cells", f"{len(labels):,}")
        cols[1].metric("Subtypes", str(len(set(labels))))
        if evr is not None:
            cols[2].metric("Variance PC1+PC2", f"{float(evr[:2].sum()) * 100:.1f}%")
