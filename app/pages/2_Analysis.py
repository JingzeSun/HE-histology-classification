"""Cross-model agreement analysis.

Reproduces the report's Figure 4 (cross-model agreement) and adds a
per-subtype breakdown of how the deployed models distribute their
predictions, plus the five H&E-irreducible confusion clusters.

Everything on this page is computed from a committed predictions dump
(``results/findings/cross_model_agreement_test_v3/predictions_dump.npz``)
over the held-out spatial test split (n = 20,122). No ``Data/`` folder and
no checkpoints are required.

NOTE: these three models are the ones analysed in the report — the
Phikon + EMA end-to-end model, the stagewise ResNet-18 **8-L1 ensemble**,
and the flat ResNet-18 + spatial baseline. The stagewise ensemble here is
the report's 8-seed ensemble, which is stronger than the single-checkpoint
stagewise model offered for live inference in the sidebar.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.core.config import RESULTS_ROOT
from app.core.sidebar import render_sidebar
from app.core.style import apply_style
from app.core.types import SUBTYPES_FLAT

st.set_page_config(page_title="Analysis", layout="wide")
apply_style()
render_sidebar()
st.title("Cross-model agreement")

NPZ = RESULTS_ROOT / "findings" / "cross_model_agreement_test_v3" / "predictions_dump.npz"

MODEL_LABELS = {
    "flat_resnet_spatial": "Flat ResNet18 + spatial",
    "phikon_ema": "Phikon + EMA (e2e)",
    "stagewise_8L1": "Stagewise 8-L1 ensemble",
}

# Five H&E-irreducible confusion clusters (report Appendix G / Table 4).
# Each: (name, member subtypes, members label, why H&E fails, resolving modality).
CLUSTERS = [
    ("1 · Tumour proliferation state",
     ["Invasive_Tumor", "Prolif_Invasive_Tumor"],
     "Invasive_Tumor ↔ Prolif_Invasive_Tumor",
     "Mitotic phase, not a separate cell identity", "Ki67 / mitotic-figure detection"),
    ("2 · Lymphocyte triad",
     ["T_Cells", "B_Cells", "Macrophages_1"],
     "T_Cells ↔ B_Cells ↔ Macrophages_1",
     "Identity defined by surface markers, not morphology", "CD3 / CD20 / CD68 IHC"),
    ("3 · Stromal-vascular continuum",
     ["Endothelial", "Stromal", "T_Cells"],
     "Endothelial ↔ Stromal ↔ infiltrating T_Cells",
     "Elongated nuclei look identical in 2-D H&E sections", "CD31 vessel-lumen marker"),
    ("4 · DCIS–myoepithelial duct",
     ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
     "DCIS_1, DCIS_2, Myoepi_ACTA2+, Myoepi_KRT15+",
     "Four layers of one anatomical duct in a single crop", "Multi-label labelling / IHC"),
    ("5 · Macrophages_2 'black hole'",
     ["Macrophages_2"],
     "Macrophages_2 → every other class",
     "M2 polarisation is marker-defined and morphologically diverse", "CD163 / CD206 IHC"),
]


@st.cache_data(show_spinner=False)
def load_dump(path_str: str):
    d = np.load(path_str, allow_pickle=True)
    return (d["gt"].astype(int), d["preds"].astype(int),
            [str(m) for m in d["model_names"]])


if not NPZ.exists():
    st.warning(f"Predictions dump not found at `{NPZ.relative_to(PROJECT_ROOT)}`.")
    st.stop()

gt, preds, model_names = load_dump(str(NPZ))
n_cells, n_models = preds.shape
model_disp = [MODEL_LABELS.get(m, m) for m in model_names]

st.caption(
    f"{n_cells:,} held-out test cells · {n_models} models "
    f"({', '.join(model_disp)}). Computed from the committed predictions dump."
)

# Per-cell agreement category against ground truth.
correct = preds == gt[:, None]              # (n, 3) bool
n_correct = correct.sum(axis=1)             # 0..3 models right
all_same = (preds[:, 0] == preds[:, 1]) & (preds[:, 1] == preds[:, 2])
cat_ge1 = n_correct >= 1                     # at least one model correct
cat_same_wrong = (~cat_ge1) & all_same       # all wrong, identical class
cat_disagree = (~cat_ge1) & (~all_same)      # all wrong, different classes

# ---------------------------------------------------------------- tabs
tab_overview, tab_subtype, tab_clusters = st.tabs(
    ["Per-class agreement (Fig. 4)", "Per-subtype prediction mix", "Confusion clusters"])

# ============================================================ Fig. 4
with tab_overview:
    st.subheader("How often do all three models fail on the same cells?")
    overall = np.array([cat_ge1.mean(), cat_same_wrong.mean(), cat_disagree.mean()]) * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("≥1 model correct", f"{overall[0]:.1f}%")
    c2.metric("All 3 same wrong", f"{overall[1]:.1f}%")
    c3.metric("All 3 disagree wrong", f"{overall[2]:.1f}%")
    st.caption(
        f"{overall[1] + overall[2]:.1f}% of cells are wrong on every model — "
        "an architecture-independent, data-bound error floor.")

    rows = []
    for c, name in enumerate(SUBTYPES_FLAT):
        mask = gt == c
        n = int(mask.sum())
        if n == 0:
            continue
        ge1 = float(cat_ge1[mask].mean()) * 100
        sw = float(cat_same_wrong[mask].mean()) * 100
        dg = float(cat_disagree[mask].mean()) * 100
        rows.append((name, n, ge1, sw, dg, sw + dg))
    rows.sort(key=lambda r: r[5])  # ascending ≥1-correct = most ambiguous on top

    names = [r[0] for r in rows]
    fig = go.Figure()
    fig.add_bar(y=names, x=[r[2] for r in rows], name="≥1 model correct",
                orientation="h", marker_color="#4caf80")
    fig.add_bar(y=names, x=[r[3] for r in rows], name="all 3 same wrong",
                orientation="h", marker_color="#c0392b")
    fig.add_bar(y=names, x=[r[4] for r in rows], name="all 3 disagree wrong",
                orientation="h", marker_color="#e8a87c")
    fig.update_layout(
        barmode="stack", height=480, xaxis_title="Share of test cells (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Minority subtypes (Macrophages_2, Prolif_Invasive_Tumor, "
        "Perivascular-Like, B_Cells, Macrophages_1) are universally "
        "unrecoverable — every model misses the same cells.")

# ============================================ Per-subtype prediction mix
with tab_subtype:
    st.subheader("Where does each model send a given true subtype?")
    true_name = st.selectbox("True subtype", SUBTYPES_FLAT, index=7)  # Macrophages_2
    true_idx = SUBTYPES_FLAT.index(true_name)
    mask = gt == true_idx
    n = int(mask.sum())
    if n == 0:
        st.caption("No test cells for this subtype.")
    else:
        st.caption(f"{n} test cells labelled **{true_name}**. "
                   "Each bar is one model's distribution of predicted subtypes "
                   "for these cells; the dashed marker is the correct class.")
        fig = go.Figure()
        for mi, disp in enumerate(model_disp):
            counts = np.bincount(preds[mask, mi], minlength=len(SUBTYPES_FLAT))
            pct = counts / counts.sum() * 100
            fig.add_bar(x=list(SUBTYPES_FLAT), y=pct, name=disp)
        fig.add_vline(x=true_idx, line_dash="dash", line_color="#888")
        fig.update_layout(
            barmode="group", height=430, yaxis_title="Predicted (%)",
            xaxis_tickangle=-40,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, width="stretch")

        # Short automatic read-out.
        acc = [float((preds[mask, mi] == true_idx).mean()) * 100 for mi in range(n_models)]
        best = int(np.argmax(acc))
        leak = {}
        for mi in range(n_models):
            wrong = preds[mask, mi][preds[mask, mi] != true_idx]
            if wrong.size:
                top = np.bincount(wrong, minlength=len(SUBTYPES_FLAT)).argmax()
                leak[model_disp[mi]] = SUBTYPES_FLAT[top]
        msg = " · ".join(f"{d}: {a:.0f}% recall" for d, a in zip(model_disp, acc))
        st.caption(f"Recall — {msg}.")
        if leak:
            st.caption("Most common wrong destination — "
                       + " · ".join(f"{d} → {c}" for d, c in leak.items()) + ".")

# ============================================ Confusion clusters
with tab_clusters:
    st.subheader("How the five clusters emerge from the error distribution")
    cl_model = st.radio("Model", model_disp, horizontal=True, key="cluster_model")
    mi = model_disp.index(cl_model)
    mpreds = preds[:, mi]
    K = len(SUBTYPES_FLAT)

    # Row-normalised confusion matrix for the selected model.
    cm = np.zeros((K, K))
    for t in range(K):
        m = gt == t
        if m.sum():
            cm[t] = np.bincount(mpreds[m], minlength=K) / m.sum() * 100
    hm = go.Figure(go.Heatmap(
        z=cm, x=list(SUBTYPES_FLAT), y=list(SUBTYPES_FLAT),
        colorscale="Blues", zmin=0, zmax=100, colorbar=dict(title="%")))
    hm.update_layout(
        height=560, xaxis_title="Predicted", yaxis_title="True",
        yaxis_autorange="reversed", xaxis_tickangle=-45,
        margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(hm, width="stretch")
    st.caption(
        "Row-normalised confusion for the selected model (diagonal = recall). "
        "The bright off-diagonal cells are the systematic confusions; grouped "
        "by biology they form the five clusters below.")

    # Decompose each cluster: of its member cells, how many are correct, how
    # many are confused with another member of the same cluster, and how many
    # escape the cluster entirely. Clusters 1-4 should hold together (high
    # within-cluster confusion); cluster 5 should mostly escape.
    st.markdown("**Each cluster's member cells, by where the model sends them**")
    names, recall, intra, escape, rates = [], [], [], [], []
    for cname, members, *_ in CLUSTERS:
        idxs = [SUBTYPES_FLAT.index(x) for x in members]
        m = np.isin(gt, idxs)
        if not m.sum():
            continue
        p, t = mpreds[m], gt[m]
        rec = float((p == t).mean()) * 100
        ins = float(((p != t) & np.isin(p, idxs)).mean()) * 100
        esc = float((~np.isin(p, idxs)).mean()) * 100
        names.append(cname.split(" · ")[0])
        recall.append(rec); intra.append(ins); escape.append(esc); rates.append(ins)
    bars = go.Figure()
    bars.add_bar(y=names, x=recall, orientation="h", name="correct (recall)",
                 marker_color="#4caf80")
    bars.add_bar(y=names, x=intra, orientation="h", name="confused within cluster",
                 marker_color="#c0392b")
    bars.add_bar(y=names, x=escape, orientation="h", name="escapes the cluster",
                 marker_color="#e8a87c")
    bars.update_layout(
        barmode="stack", height=300, xaxis_title="Share of member cells (%)",
        yaxis_autorange="reversed",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(bars, width="stretch")
    st.caption(
        "Clusters 1, 3 and 4 are genuine confusion blocks — most errors stay "
        "inside the cluster (red). The lymphocyte triad (2) and Macrophages_2 "
        "(5) instead leak out to Stromal/Tumour (orange), the cross-lineage "
        "boundary the report flags as the hardest — Macrophages_2 escapes "
        "essentially 100% of the time, the 'black hole' effect.")

    rate_by_name = dict(zip(names, rates))
    st.dataframe(
        [{"Cluster": c,
          "Within-cluster confusion": f"{rate_by_name.get(c.split(' · ')[0], 0):.1f}%",
          "Members": mem_label, "Why H&E cannot resolve it": b,
          "Modality that resolves it": mod}
         for c, _members, mem_label, b, mod in CLUSTERS],
        width="stretch", hide_index=True)
