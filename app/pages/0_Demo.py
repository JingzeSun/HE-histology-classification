"""Fixed 30-second demo — preview the canned Phikon prediction on
Invasive_Tumor/cell_100002_100.png.

This page mirrors the Single-Image page's render but trades the file
uploader / sidebar-driven model picker for a one-click "Predict"
button. Pipeline / backbone / spatial-features are hard-coded to the
deployment SOTA combination (E2E + Phikon EMA + 5-dim spatial
features), and the prediction itself is the canned NPZ baked from a
real server-side Phikon run (see app/scripts/generate_canned_result.py).
The 1-second spinner that load_canned introduces is what turns the
demo into a "press button → result" UX without needing a GPU loaded.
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

import json

from app.core.cam_helper import cam_peak_offcenter, overlay_cam
from app.core.canned_results import CANNED_DIR, has_canned_for, load_canned
from app.core.config import LOW_CONFIDENCE_THRESHOLD
from app.core.ihc_assets import get_marker_meta
from app.core.spatial_context import deserialise_summary
from app.core.style import apply_style
from app.core.triage import recommend_ihc
from app.core.types import LINEAGES, SUBTYPES_FLAT
from app.core.visualizations import (
    spatial_layout_figure,
    spatial_lineage_pie,
)


st.set_page_config(page_title="Demo", layout="wide")
apply_style()
st.title("Demo · one-click prediction")
st.caption(
    "Fixed inputs (Invasive_Tumor / cell_100002_100 · E2E · Phikon + EMA + "
    "spatial features). The model output is the canned result from a real "
    "Phikon run — the 1-second spinner mimics the live forward pass so the "
    "UX matches what a clinician would see on a GPU-backed deployment."
)

# NOTE: this page intentionally skips the spatial-context cache prewarm
# (~6 s on first cold call). The right-side neighbour panel for the
# canned demo cell is pre-baked into a small JSON sidecar
# (cell_100002_100.neighbours.json), so we don't need _centroid_lookup
# or cell_class_map at all. Regenerate via
# `python -m app.scripts.generate_canned_neighbours --image ...`
# when the demo's cell_id changes.

# ---- Fixed demo inputs ---------------------------------------------------

DEMO_IMAGE_PATH = (
    PROJECT_ROOT / "app" / "assets" / "demo_images" / "Invasive_Tumor"
    / "cell_100002_100.png"
)
DEMO_PIPELINE = "e2e"
DEMO_BACKBONE = "phikon"

if not DEMO_IMAGE_PATH.exists():
    st.error(
        f"Demo image missing at {DEMO_IMAGE_PATH.relative_to(PROJECT_ROOT)}. "
        "Re-pull the repo or run scripts/pick_demo_cell.py."
    )
    st.stop()
if not has_canned_for(DEMO_IMAGE_PATH.name, DEMO_BACKBONE):
    st.error(
        f"Canned NPZ missing for ({DEMO_IMAGE_PATH.name}, {DEMO_BACKBONE}). "
        "Regenerate with `python -m app.scripts.generate_canned_result "
        "--pipeline e2e --backbone phikon --image "
        f"Data/Invasive_Tumor/{DEMO_IMAGE_PATH.name}`."
    )
    st.stop()

image = Image.open(DEMO_IMAGE_PATH).convert("RGB")
image_filename = DEMO_IMAGE_PATH.name

# Persist click across reruns so sidebar interactions don't blank the page.
if "demo_predicted" not in st.session_state:
    st.session_state.demo_predicted = False

preview_col, button_col = st.columns([2, 3])
with preview_col:
    st.caption("Input H&E — Invasive_Tumor / cell_100002")
    st.image(image, width="stretch")
with button_col:
    st.markdown("&nbsp;")
    st.markdown(
        "**Model:** E2E · Phikon ViT-B/16 + EMA + 5-dim spatial features  \n"
        "**Test-set hier_acc:** 0.6107 · **ECE:** 0.005"
    )
    if st.button("Predict", type="primary", use_container_width=True):
        st.session_state.demo_predicted = True
    if st.session_state.demo_predicted:
        if st.button("Reset", use_container_width=True):
            st.session_state.demo_predicted = False
            st.rerun()

if not st.session_state.demo_predicted:
    st.info("Click **Predict** to run the model.")
    st.stop()


# ---- Canned replay (1-second fake spinner) ------------------------------

with st.spinner("Running model on image..."):
    result = load_canned(image_filename, DEMO_BACKBONE)

# Load the pre-baked NeighbourSummary instead of recomputing
# neighbour_summary() at runtime — that call costs ~6 s cold because it
# walks Data/ + parses cbr.csv + fits sklearn NearestNeighbors. For the
# demo cell_id those values never change, so the JSON sidecar gives the
# exact same panel content in <1 ms.
_neigh_path = CANNED_DIR / f"{DEMO_IMAGE_PATH.stem}.neighbours.json"
if _neigh_path.exists():
    neigh = deserialise_summary(json.loads(_neigh_path.read_text(encoding="utf-8")))
else:
    # Fallback for environments where the JSON wasn't regenerated.
    from app.core.spatial_context import neighbour_summary
    from pipeline.lib.data_utils import extract_cell_id
    cell_id_fallback = extract_cell_id(DEMO_IMAGE_PATH)
    neigh = (neighbour_summary(int(cell_id_fallback))
             if cell_id_fallback is not None else None)


# ============================================================
# 1. Headline
# ============================================================

st.subheader(f"{SUBTYPES_FLAT[result.subtype_pred]} · {LINEAGES[result.lineage_pred]}")
st.caption(
    f"debug · backbone={result.backbone} · pipeline={result.pipeline} · "
    f"extras={result.extras}"
)
st.metric("Confidence (Top-1)", f"{result.confidence:.1%}")
if result.confidence < LOW_CONFIDENCE_THRESHOLD:
    st.error(f"Below {LOW_CONFIDENCE_THRESHOLD:.0%} — uncertain.")


# ============================================================
# 2. Image evidence — H&E + Score-CAM, with neighbour context inlined
#    on the right when CAM peak drifts off-centre.
# ============================================================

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
        st.image(image, width="stretch")
    with img_right:
        st.caption("Score-CAM (model attention)")
        if result.cam is not None:
            st.image(overlay_cam(image, result.cam), width="stretch")
        else:
            st.info("CAM not available for this backbone.")


# ============================================================
# 3. Per-class confidence — Lineage / Subtype / Top-3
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
# 4. Suggested IHC stain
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


# ============================================================
# 5. Neighbour context — pie + spatial scatter
#    Skipped when already inlined next to Score-CAM.
# ============================================================

if not neighbour_inline:
    st.divider()
    st.markdown("### 🧭 Neighbour context")

    if neigh is None or neigh.n_neighbours == 0:
        st.info("No neighbour information available for this cell.")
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
