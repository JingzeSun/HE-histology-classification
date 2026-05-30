"""Shared readers for the committed evaluation result files.

These let the report-figure scripts pull their numbers straight from the
saved result files under ``results/`` instead of hard-coding them, so the
figures reproduce directly from committed data (matplotlib only — no
``Data/`` and no model checkpoints required).

Two formats are supported:
  * ``evaluation_summary.txt`` written by the e2e / stagewise / flat / gene
    evaluators (section-structured key: value text).
  * the pixel-baseline ``summary.json`` (nested ``val`` / ``test`` blocks).
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def read_eval_summary(path) -> dict:
    """Parse an ``evaluation_summary.txt`` into the three core metrics.

    Returns ``{hier_acc, lineage_f1, subtype_f1}``. The two macro-F1 values
    are read section-aware (the first ``macro_f1:`` under ``Lineage
    metrics:`` and under ``Subtype metrics:`` respectively).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")

    def section_macro_f1(header: str) -> float:
        block = re.search(re.escape(header) + r"(.*?)(?:\n\s*\n|\Z)", text, re.S)
        if not block:
            raise ValueError(f"{header!r} section not found in {path}")
        mm = re.search(r"macro_f1:\s*([0-9.eE+-]+)", block.group(1))
        if not mm:
            raise ValueError(f"macro_f1 not found under {header!r} in {path}")
        return float(mm.group(1))

    ha = re.search(r"hierarchical_accuracy:\s*([0-9.eE+-]+)", text)
    if not ha:
        raise ValueError(f"hierarchical_accuracy not found in {path}")

    return {
        "hier_acc": float(ha.group(1)),
        "lineage_f1": section_macro_f1("Lineage metrics:"),
        "subtype_f1": section_macro_f1("Subtype metrics:"),
    }


def read_flat_summary(path) -> dict:
    """Parse the flat 13-class ``evaluation_summary.txt``.

    The flat evaluator uses a different layout: overall ``accuracy`` is the
    hierarchical accuracy, the aggregate ``macro_f1`` is the subtype macro-F1,
    and ``lineage_macro_f1`` is derived separately. ECE is stored here too.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")

    def grab(key: str) -> float:
        m = re.search(rf"^{re.escape(key)}:\s*([0-9.eE+-]+)", text, re.M)
        if not m:
            raise ValueError(f"{key!r} not found in {path}")
        return float(m.group(1))

    return {
        "hier_acc": grab("accuracy"),
        "lineage_f1": grab("lineage_macro_f1"),
        "subtype_f1": grab("macro_f1"),
        "ece": grab("ece"),
    }


def read_pixel_summary(path, split: str = "test") -> dict:
    """Read the pixel-baseline ``summary.json`` (``test`` block by default).

    Includes ECE, which (unlike the .txt summaries) is stored in this file.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    blk = data[split]
    return {
        "hier_acc": blk["hierarchical_accuracy"],
        "lineage_f1": blk["lineage_macro_f1"],
        "subtype_f1": blk["subtype_macro_f1"],
        "ece": blk.get("ece_lineage"),
    }
