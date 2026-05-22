"""Compare two evaluation runs side by side."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.core.config import RESULTS_ROOT
from app.core.results_loader import list_eval_runs, parse_summary
from app.core.sidebar import render_sidebar
from app.core.style import apply_style


st.set_page_config(page_title="Compare", layout="wide")
apply_style()
render_sidebar()
st.title("Compare")

runs = list_eval_runs(RESULTS_ROOT)
if not runs:
    st.caption(f"No runs in `{RESULTS_ROOT.relative_to(PROJECT_ROOT)}`.")
    st.stop()

# Use the path relative to results/ as the display name so nested runs
# (e2e/<run>, stagewise/<run>, gene_baseline/marker/test, ...) don't collide.
names = [str(r.relative_to(RESULTS_ROOT)).replace("\\", "/") for r in runs]
runs_by_name = dict(zip(names, runs))

# Default A=Phikon SOTA, B=gene_baseline reference if both present —
# gives users the most informative comparison out-of-the-box.
def _idx(target: str, fallback: int) -> int:
    for i, n in enumerate(names):
        if target in n:
            return i
    return min(fallback, len(names) - 1)

left_name = st.selectbox("Run A", names, index=_idx("phikon_v7_full_ema_test", 0))
right_name = st.selectbox("Run B", names, index=_idx("gene_baseline/marker/test", 1))

left = parse_summary(runs_by_name[left_name] / "evaluation_summary.txt")
right = parse_summary(runs_by_name[right_name] / "evaluation_summary.txt")

keys = sorted(set(left) | set(right))
rows = []
for k in keys:
    a = left.get(k)
    b = right.get(k)
    delta = (b - a) if (a is not None and b is not None) else None
    rows.append({"metric": k, left_name: a, right_name: b, "Δ": delta})
st.dataframe(rows, use_container_width=True, hide_index=True)

st.caption(
    f"Showing {len(runs)} evaluation runs from `results/`. "
    "Each summary parses `key: value` lines; non-numeric fields are skipped."
)
