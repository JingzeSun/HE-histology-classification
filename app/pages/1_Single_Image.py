"""One image in, prediction + decision-support panels out.

Layout (top → bottom):
    1. Headline (predicted subtype · lineage, confidence metric)
    2. Image evidence — 2 panels: input H&E + Score-CAM
    3. Per-class confidence — Lineage bar / Subtype bar / Top-3 table
    4. Suggested IHC stain — full-width card with marker thumbnails
    5. Neighbour context — pie chart + spatial scatter side by side
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
from PIL import Image

from app.core.cam_helper import cam_peak_offcenter, overlay_cam
from app.core.canned_results import has_canned_for, load_canned
from app.core.config import LOW_CONFIDENCE_THRESHOLD
from app.core.ihc_assets import get_marker_meta
from app.core.inference import get_predictor
from app.core.sidebar import render_sidebar
from app.core.spatial_context import neighbour_summary
from app.core.style import apply_style
from app.core.triage import recommend_ihc
from app.core.types import LINEAGES, SUBTYPES_FLAT
from app.core.visualizations import (
    spatial_layout_figure,
    spatial_lineage_pie,
)


st.set_page_config(page_title="Single image", layout="wide")
apply_style()
cfg = render_sidebar()
st.title("Single image")

# Warm the three cold caches the rest of this page touches: neighbour
# centroids/kNN + class map (~6 s combined) and the 5-dim spatial
# feature lookup (~13 s) the E2E / stagewise predictors hit when the
# user toggles spatial features on. Idempotent — all three are
# `st.cache_resource` / `lru_cache`, so if streamlit_app.py already
# warmed them this is a sub-millisecond no-op. If the user deep-linked
# here without visiting the home page first, the spinner covers the
# combined ~20 s cold-build cost up-front instead of stalling the
# CAM / right-side panel after the canned prediction spinner ends.
try:
    from app.core.model_loader import load_spatial_lookup
    from app.core.spatial_context import _centroid_lookup, cell_class_map
    with st.spinner("Preparing spatial context + feature caches (one-time, ~20 s)…"):
        _centroid_lookup()
        cell_class_map()
        load_spatial_lookup()
except Exception:
    pass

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

# Always extract cell_id from filename (`cell_<id>_100.png`) — the spatial
# context panel needs it even when `cfg.use_spatial` is off; we only PASS
# it to the predictor when the user wants the spatial-feature branch active.
cell_id: int | None = None
if image_filename:
    from pipeline.lib.data_utils import extract_cell_id
    cell_id = extract_cell_id(Path(image_filename))

aux_thr = cfg.aux_fusion_threshold if cfg.aux_fusion_on else 0.0
predict_kwargs = {"with_cam": True}
# Only feed cell_id to the model when the user has enabled spatial features —
# otherwise the model runs in image-only mode (zero spatial vector).
if cfg.use_spatial and cell_id is not None:
    predict_kwargs["cell_id"] = cell_id

# Demo short-circuit: when a canned NPZ exists for this (filename, backbone)
# pair AND the user is in the same configuration the cache was built for
# (real model + spatial features on), replay the cached PredictionResult
# under a fake spinner. The canned loader sleeps 1 s on replay so the UX
# matches a real GPU forward pass. Toggle `use_mock` or `use_spatial` in
# the sidebar to bypass and re-run the live model.
canned_active = (
    image_filename is not None
    and cfg.use_spatial
    and not cfg.use_mock
    and has_canned_for(image_filename, cfg.backbone)
)

if canned_active:
    with st.spinner("Running model on image..."):
        result = load_canned(image_filename, cfg.backbone)
else:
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


# ============================================================
# 1. Headline
# ============================================================

st.subheader(f"{SUBTYPES_FLAT[result.subtype_pred]} · {LINEAGES[result.lineage_pred]}")
st.caption(
    f"debug · backbone={result.backbone} · pipeline={result.pipeline} · extras={result.extras}"
)
st.metric("Confidence (Top-1)", f"{result.confidence:.1%}")
if result.confidence < LOW_CONFIDENCE_THRESHOLD:
    st.error(f"Below {LOW_CONFIDENCE_THRESHOLD:.0%} — uncertain.")


# ============================================================
# 2. Image evidence — H&E + Score-CAM, with neighbour context
#    inlined to the right when CAM peak drifts off-centre (the model is
#    relying on neighbours instead of the target cell).
# ============================================================

# Compute neighbour summary up-front so we can decide whether to embed it
# next to Score-CAM or render it as the standalone Section 5 below.
neigh = neighbour_summary(int(cell_id)) if cell_id is not None else None
cam_offcenter = cam_peak_offcenter(result.cam) if result.cam is not None else False
neighbour_inline = bool(
    cam_offcenter and neigh is not None and neigh.n_neighbours > 0
)

st.divider()
st.markdown("### Image evidence")

if neighbour_inline:
    img_left, img_mid, img_right = st.columns([1, 1, 1.15])
    with img_left:
        st.caption("Input H&E")
        st.image(image, width="stretch")
    with img_mid:
        st.caption("Score-CAM (model attention)")
        st.image(overlay_cam(image, result.cam), width="stretch")
    with img_right:
        st.caption("Neighbour lineage mix")
        st.plotly_chart(
            spatial_lineage_pie(neigh.lineage_counts),
            use_container_width=True,
        )
        st.caption("Spatial layout (target ★, 80 px circle)")
        st.plotly_chart(
            spatial_layout_figure(neigh),
            use_container_width=True,
        )
    st.warning(
        "🛰 **Score-CAM peak is off-centre — the model is paying attention to "
        "neighbouring cells more than the target cell itself.** Read this "
        "prediction as a *tissue-context* call: the right panel shows the "
        "local environment driving the decision. "
        f"({neigh.n_neighbours} cells within {neigh.radius_px:.0f} px — "
        + " · ".join(f"{name}×{n}" for name, n in list(neigh.subtype_counts.items())[:5])
        + ")"
    )
else:
    img_left, img_right = st.columns(2)
    with img_left:
        st.caption("Input H&E")
        # `width="stretch"` is the post-deprecation replacement for
        # `use_column_width=True` — silently ignored on older streamlit.
        st.image(image, width="stretch")
    with img_right:
        st.caption("Score-CAM (model attention)")
        if result.cam is not None:
            st.image(overlay_cam(image, result.cam), width="stretch")
        else:
            st.info("CAM not available for this backbone.")


# ============================================================
# 3. Per-class confidence — classic 3 panels (Lineage / Subtype / Top-3)
# ============================================================

st.divider()
st.markdown("### Per-class confidence")

c1, c2 = st.columns(2)
with c1:
    st.caption("Lineage")
    st.bar_chart({"prob": dict(zip(LINEAGES, result.lineage_probs.tolist()))})
with c2:
    st.caption("Subtype")
    st.bar_chart(
        {"prob": dict(zip(SUBTYPES_FLAT, result.subtype_probs_global.tolist()))}
    )

top3 = np.argsort(-result.subtype_probs_global)[:3]
st.markdown("**Top-3**")
st.table([
    {
        "rank": i + 1,
        "subtype": SUBTYPES_FLAT[idx],
        "prob": f"{result.subtype_probs_global[idx]:.3f}",
    }
    for i, idx in enumerate(top3)
])


# ============================================================
# 4. Suggested IHC stain — full-width with thumbnail per marker
# ============================================================

st.divider()
st.markdown("### 💉 Suggested IHC stain")

ihc = recommend_ihc(result.subtype_probs_global)
if ihc is None:
    if result.confidence >= 0.85:
        st.info("Top-1 is high-confidence — no follow-up stain recommended.")
    else:
        st.info(
            "Top-2 prediction pair is not on a known H&E confusion boundary; "
            "no specific IHC marker recommended."
        )
else:
    if ihc.cluster is not None:
        c = ihc.cluster
        # Top mutual rates that put this cluster on the report's radar.
        if c.top_pairs:
            pair_bits = " · ".join(
                f"{a} ↔ {b}: {r:.1%}" for a, b, r in c.top_pairs
            )
            pair_caption = f"<br><small><i>Driving confusions — {pair_bits}</i></small>"
        else:
            pair_caption = (
                "<br><small><i>Single-direction outflow — Mac_2 leaks into many "
                "classes without a mutual partner.</i></small>"
            )
        st.markdown(
            f"<div style='display:inline-block; padding:3px 10px; border-radius:12px;"
            f" background:#EEE; font-size:12px; color:#444; margin-bottom:6px;'>"
            f"Cluster {c.cluster_id} · <b>{c.name}</b></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"To distinguish **{ihc.pair[0]}** from **{ihc.pair[1]}**:  \n"
            f"<small>{c.biology}</small>{pair_caption}<br>"
            f"<small><b>Panel rationale:</b> {ihc.rationale}</small>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"To distinguish **{ihc.pair[0]}** from **{ihc.pair[1]}**:  \n"
            f"<small>{ihc.rationale}</small>",
            unsafe_allow_html=True,
        )
    cards = st.columns(len(ihc.markers))
    for col, marker in zip(cards, ihc.markers):
        meta = get_marker_meta(marker)
        with col:
            if meta is None:
                st.markdown(f"**{marker}**")
                continue
            # Coloured badge with pattern hint glyph.
            st.markdown(
                (f"<div style='border-radius: 8px; padding: 10px 12px;"
                 f" background: {meta.colour_hex}22;"
                 f" border-left: 5px solid {meta.colour_hex};'>"
                 f"<div style='font-size: 18px; font-weight: 600;"
                 f" color: {meta.colour_hex};'>"
                 f"{meta.name}"
                 f" <span style='font-size: 14px; opacity: 0.85;'>"
                 f"({meta.pattern_glyph} {meta.target})</span>"
                 f"</div>"
                 f"<div style='font-size: 12px; color: #555; margin-top: 4px;'>"
                 f"{meta.description}</div>"
                 f"</div>"),
                unsafe_allow_html=True,
            )
            if meta.image_path is not None:
                st.image(
                    str(meta.image_path),
                    width="stretch",
                    caption=f"{marker} positive example (illustrative)",
                )
            else:
                st.caption(
                    "_No example image bundled for this marker._  \n"
                    "_Run_ `python -m app.scripts.generate_ihc_examples` "
                    "_to render one._"
                )


# ============================================================
# 5. Neighbour context — pie + spatial scatter
#    Skipped when the panels were inlined next to Score-CAM (off-centre case).
# ============================================================

if not neighbour_inline:
    st.divider()
    st.markdown("### 🧭 Neighbour context")

    if neigh is None or neigh.n_neighbours == 0:
        if cell_id is None:
            st.info(
                "Neighbour context requires a dataset cell "
                "(filename `cell_<id>_100.png`) so the neighbourhood "
                "can be looked up in cbr.csv."
            )
        else:
            st.info(f"cell_id {cell_id} has no neighbours within 80 px.")
    else:
        pie_col, map_col = st.columns([1.0, 1.2])
        with pie_col:
            st.caption("Lineage mix among neighbours")
            st.plotly_chart(
                spatial_lineage_pie(neigh.lineage_counts),
                use_container_width=True,
            )
        with map_col:
            st.caption(
                "Spatial layout — target cell ★ surrounded by neighbours, "
                "coloured by lineage; circle = 80 px radius."
            )
            st.plotly_chart(
                spatial_layout_figure(neigh),
                use_container_width=True,
            )

        if neigh.subtype_counts:
            top_subs = list(neigh.subtype_counts.items())[:5]
            st.caption(
                f"**{neigh.n_neighbours} cells** within {neigh.radius_px:.0f} px · "
                + " · ".join(f"{name}×{n}" for name, n in top_subs)
            )
