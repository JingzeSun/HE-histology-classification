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

names = [r.name for r in runs]
left_name = st.selectbox("Run A", names, index=0)
right_name = st.selectbox("Run B", names, index=min(1, len(names) - 1))

left = parse_summary(next(r for r in runs if r.name == left_name) / "evaluation_summary.txt")
right = parse_summary(next(r for r in runs if r.name == right_name) / "evaluation_summary.txt")

keys = sorted(set(left) | set(right))
rows = []
for k in keys:
    a = left.get(k)
    b = right.get(k)
    delta = (b - a) if (a is not None and b is not None) else None
    rows.append({"metric": k, left_name: a, right_name: b, "Δ": delta})
st.dataframe(rows, use_container_width=True, hide_index=True)
