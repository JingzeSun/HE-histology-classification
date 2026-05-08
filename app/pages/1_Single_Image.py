"""One image in, prediction + CAM out."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
from PIL import Image

from app.core.cam_helper import overlay_cam
from app.core.config import LOW_CONFIDENCE_THRESHOLD
from app.core.inference import get_predictor
from app.core.sidebar import render_sidebar
from app.core.style import apply_style
from app.core.types import LINEAGES, SUBTYPES_FLAT


st.set_page_config(page_title="Single image", layout="wide")
apply_style()
cfg = render_sidebar()
st.title("Single image")

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
demo_dir = PROJECT_ROOT / "app" / "assets" / "demo_images"
demo_files = sorted(demo_dir.rglob("*.png")) if demo_dir.exists() else []
demo_choice = st.selectbox(
    "Or pick a demo",
    options=["(none)"] + [str(p.relative_to(demo_dir)) for p in demo_files],
)

image: Image.Image | None = None
image_filename: str | None = None
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    image_filename = uploaded.name
elif demo_choice != "(none)":
    demo_path = demo_dir / demo_choice
    image = Image.open(demo_path).convert("RGB")
    image_filename = demo_path.name

if image is None:
    st.stop()

# Extract cell_id from filename (`cell_<id>_100.png`) to enable the spatial
# branch when the user toggles "Spatial features" and the model has spatial_dim>0.
cell_id: int | None = None
if cfg.use_spatial and image_filename:
    from pipeline.lib.data_utils import extract_cell_id
    cell_id = extract_cell_id(Path(image_filename))

aux_thr = cfg.aux_fusion_threshold if cfg.aux_fusion_on else 0.0
predict_kwargs = {"with_cam": True}
if cell_id is not None:
    predict_kwargs["cell_id"] = cell_id
try:
    predictor = get_predictor(
        cfg.pipeline, cfg.backbone,
        use_mock=cfg.use_mock,
        aux_fusion_threshold=aux_thr,
    )
    result = predictor.predict(image, **predict_kwargs)
except NotImplementedError:
    predictor = get_predictor(
        cfg.pipeline, cfg.backbone,
        use_mock=True,
        aux_fusion_threshold=aux_thr,
    )
    result = predictor.predict(image, **predict_kwargs)

left, right = st.columns(2)
with left:
    st.subheader("Input")
    st.image(image, use_column_width=True)
with right:
    st.subheader("Score-CAM")
    if result.cam is not None:
        st.image(overlay_cam(image, result.cam), use_column_width=True)

st.divider()

st.subheader(f"{SUBTYPES_FLAT[result.subtype_pred]} · {LINEAGES[result.lineage_pred]}")
st.caption(f"debug · backbone={result.backbone} · pipeline={result.pipeline} · extras={result.extras}")
st.metric("Confidence", f"{result.confidence:.1%}")
if result.confidence < LOW_CONFIDENCE_THRESHOLD:
    st.error(f"Below {LOW_CONFIDENCE_THRESHOLD:.0%} — uncertain.")

c1, c2 = st.columns(2)
with c1:
    st.caption("Lineage")
    st.bar_chart({"prob": dict(zip(LINEAGES, result.lineage_probs.tolist()))})
with c2:
    st.caption("Subtype")
    st.bar_chart({"prob": dict(zip(SUBTYPES_FLAT, result.subtype_probs_global.tolist()))})

top3 = np.argsort(-result.subtype_probs_global)[:3]
st.subheader("Top-3")
st.table([
    {"rank": i + 1, "subtype": SUBTYPES_FLAT[idx], "prob": f"{result.subtype_probs_global[idx]:.3f}"}
    for i, idx in enumerate(top3)
])
