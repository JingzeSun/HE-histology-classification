"""Parse evaluation_summary.txt. e2e and stagewise share the same fields."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List


_KV_RE = re.compile(r"^\s*([A-Za-z0-9_./() -]+?)\s*[:=]\s*([-\d.]+)\s*$")


def parse_summary(path: Path) -> Dict[str, float]:
    """Pull `key: number` lines into a dict. Skip everything else."""
    out: Dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _KV_RE.match(line)
        if not m:
            continue
        try:
            out[m.group(1).strip()] = float(m.group(2))
        except ValueError:
            continue
    return out


def read_run_metrics(summary_path: Path) -> Dict[str, float]:
    """Normalise a run's metrics to a common 4-field schema across formats.

    Returns ``{hier_acc, lineage_f1, subtype_f1, ece}`` (missing fields omitted).
    Handles the hierarchical e2e/stagewise/gene layout (``Lineage metrics:`` /
    ``Subtype metrics:`` / ``hierarchical_accuracy``) and the flat 13-class
    layout (overall ``accuracy`` + ``macro_f1`` + ``lineage_macro_f1`` + ``ece``).
    """
    if not summary_path.exists():
        return {}
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    out: Dict[str, float] = {}

    def grab(pattern: str):
        m = re.search(pattern, text, re.M)
        return float(m.group(1)) if m else None

    if "Lineage metrics:" in text:  # hierarchical layout
        def section_f1(header: str):
            blk = re.search(re.escape(header) + r"(.*?)(?:\n\s*\n|\Z)", text, re.S)
            if not blk:
                return None
            mm = re.search(r"macro_f1:\s*([0-9.eE+-]+)", blk.group(1))
            return float(mm.group(1)) if mm else None
        out["hier_acc"] = grab(r"hierarchical_accuracy:\s*([0-9.eE+-]+)")
        out["lineage_f1"] = section_f1("Lineage metrics:")
        out["subtype_f1"] = section_f1("Subtype metrics:")
    else:                            # flat 13-class layout
        out["hier_acc"] = grab(r"^accuracy:\s*([0-9.eE+-]+)")
        out["lineage_f1"] = grab(r"^lineage_macro_f1:\s*([0-9.eE+-]+)")
        out["subtype_f1"] = grab(r"^macro_f1:\s*([0-9.eE+-]+)")
    # ECE line is written as "ECE:" (e2e/stagewise/gene) or "ece:" (flat),
    # so match case-insensitively.
    m = re.search(r"^ece(?:_lineage)?:\s*([0-9.eE+-]+)", text, re.M | re.I)
    if m:
        out["ece"] = float(m.group(1))
    return {k: v for k, v in out.items() if v is not None}


def list_eval_runs(results_root: Path) -> List[Path]:
    """Find all subdirs (any depth) that contain an evaluation_summary.txt.

    Runs are nested by pipeline family:
        results/e2e/<run>/evaluation_summary.txt
        results/stagewise/<run>/evaluation_summary.txt
        results/flat/<run>/evaluation_summary.txt
        results/gene_baseline/<variant>/<split>/evaluation_summary.txt
        results/<top-level-run>/evaluation_summary.txt   (e.g. cellgraph_m2_test)
    """
    if not results_root.exists():
        return []
    return sorted(p.parent for p in results_root.rglob("evaluation_summary.txt"))
