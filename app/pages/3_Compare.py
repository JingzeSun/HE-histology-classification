"""Compare the deployable models on the held-out spatial test split.

Only the four models that the app can actually run are shown (the four
registry checkpoints), plus the 12-marker gene baseline as the molecular
reference ceiling. Metrics are read from each run's committed
evaluation_summary.txt and normalised to a common schema, so the flat
ViT layout and the hierarchical layout line up.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.graph_objects as go
import streamlit as st

from app.core.config import RESULTS_ROOT
from app.core.results_loader import read_run_metrics
from app.core.sidebar import render_sidebar
from app.core.style import apply_style

st.set_page_config(page_title="Compare", layout="wide")
apply_style()
render_sidebar()
st.title("Compare models")

# Curated: the four app-runnable models + the gene-baseline reference.
# Display label -> evaluation_summary.txt directory (relative to results/).
RUNS = {
    "e2e · Phikon + EMA": "e2e/phikon_v7_full_ema_test",
    "e2e · Virchow2 v9": "e2e/virchow2_v9_immune13_b64_hieracc_test",
    "stagewise · ResNet18 + spatial": "stagewise/C_spatial_test",
    "flat · ViT-B/16": "flat/vit_b128_v2_weights_test",
    "gene baseline · 12 markers (reference)": "gene_baseline/marker/test",
}
METRICS = [("hier_acc", "Hierarchical acc."),
           ("lineage_f1", "Lineage macro-F1"),
           ("subtype_f1", "Subtype macro-F1"),
           ("ece", "ECE (lower better)")]

# ECE is written into the evaluation_summary.txt for the stagewise, flat and
# gene runs, but the e2e evaluator wrote it only to each run's
# metrics_summary.png. Supply the two e2e values read off those figures so
# the calibration column is complete (Phikon 0.005, Virchow2 v9 0.032).
ECE_OVERRIDE = {
    "e2e · Phikon + EMA": 0.005,
    "e2e · Virchow2 v9": 0.032,
}

st.caption(
    "The four deployable models on the held-out spatial test split, with the "
    "12-marker gene baseline as the molecular ceiling. Numbers are read from "
    "each run's committed `evaluation_summary.txt`.")

data = {}
for label, rel in RUNS.items():
    m = read_run_metrics(RESULTS_ROOT / rel / "evaluation_summary.txt")
    if m:
        if "ece" not in m and label in ECE_OVERRIDE:
            m["ece"] = ECE_OVERRIDE[label]
        data[label] = m

if not data:
    st.warning("No committed evaluation summaries found for the curated runs.")
    st.stop()

# ---- normalised metric table
rows = []
for label, m in data.items():
    row = {"model": label}
    for key, disp in METRICS:
        v = m.get(key)
        row[disp] = round(v, 4) if v is not None else None
    rows.append(row)
st.dataframe(rows, width="stretch", hide_index=True)

# ---- grouped bar chart over the three accuracy/F1 metrics
labels = list(data.keys())
fig = go.Figure()
for key, disp in METRICS[:3]:
    fig.add_bar(name=disp, x=labels, y=[data[l].get(key) for l in labels])
fig.update_layout(
    barmode="group", height=440, yaxis_title="Score", yaxis_range=[0, 1],
    xaxis_tickangle=-20,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(l=10, r=10, t=30, b=10),
)
st.plotly_chart(fig, width="stretch")

st.caption(
    "The image models cluster near 0.61 hierarchical accuracy; the gene "
    "baseline reaches 0.77, quantifying the H&E modality ceiling. "
    "ECE is parsed from each run's summary (stagewise / flat / gene); the two "
    "e2e values (Phikon 0.005, Virchow2 0.032) are read from each run's "
    "metrics_summary.png, which is where the e2e evaluator recorded them.")
