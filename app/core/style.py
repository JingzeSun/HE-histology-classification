"""Inject the shared stylesheet into every page."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "style.css"


def apply_style() -> None:
    if not _CSS_PATH.exists():
        return
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
