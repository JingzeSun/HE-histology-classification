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
