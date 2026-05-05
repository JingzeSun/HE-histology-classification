"""
Compare any two pipelines' evaluation outputs head-to-head.

All three deployment-candidate pipelines (flat / e2e / stagewise) write an
`evaluation_summary.txt` with the same field names, plus a matching set of
plots (`confusion_lineage.png`, etc.). This script parses any two such
summary files, joins them on metric name, and produces a Markdown + CSV
table plus a side-by-side confusion-matrix image.

The arg names are `--baseline-eval` and `--stagewise-eval` for historical
reasons (the original use case was e2e vs stagewise); in practice either
side can be any pipeline's eval directory.

Usage:
    # e2e vs stagewise (the original)
    python scripts/compare_pipelines.py \
        --baseline-eval  results/e2e/vit_b128_v4_aux \
        --stagewise-eval results/stagewise/test_calibrated \
        --output         results/comparison/e2e_v4_vs_stagewise.md

    # flat vs stagewise
    python scripts/compare_pipelines.py \
        --baseline-eval  results/flat/vit_b128_v2_weights \
        --stagewise-eval results/stagewise/test_calibrated \
        --output         results/comparison/flat_v2_vs_stagewise.md

    # flat vs e2e (despite the arg names, this works)
    python scripts/compare_pipelines.py \
        --baseline-eval  results/flat/vit_b128_v2_weights \
        --stagewise-eval results/e2e/vit_b128_v4_aux \
        --output         results/comparison/flat_v2_vs_e2e_v4.md \
        --title          "flat v2 vs e2e v4"
"""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np


SCALAR_KEYS = [
    # Lineage
    "macro_f1", "balanced_accuracy", "top2_accuracy",
    # Hierarchical
    "lineage_acc", "subtype_acc", "hierarchical_accuracy",
]


# ------------------------------------------------------------
# Summary Parsing
# ------------------------------------------------------------

def _parse_summary(path: Path):
    """Parse evaluation_summary.txt into a flat dict.

    Section headers (lines ending with ':') are kept as a section context,
    so a key like 'macro_f1' from the Subtype section is stored as
    'Subtype.macro_f1' to disambiguate from 'Lineage.macro_f1'.
    """
    flat = {}
    section = None
    if not path.exists():
        raise FileNotFoundError(f"Summary file not found: {path}")
    with path.open("r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line.strip().endswith(":") and ": " not in line:
                section = line.strip().rstrip(":").strip()
                continue
            if ": " not in line:
                continue
            key, value = line.split(": ", 1)
            key = key.strip()
            value = value.strip()
            qualified = f"{section}.{key}" if section else key
            flat[qualified] = value
    return flat


# ------------------------------------------------------------
# Value Coercion
# ------------------------------------------------------------

def _coerce_scalar(value: str):
    try:
        return float(value)
    except ValueError:
        return None


def _coerce_list(value: str):
    try:
        out = ast.literal_eval(value)
    except Exception:
        return None
    if isinstance(out, (list, tuple)):
        return list(out)
    return None


# ------------------------------------------------------------
# Row Builders
# ------------------------------------------------------------

def _scalar_rows(baseline, stagewise):
    rows = []
    for section in ("Lineage metrics", "Hierarchical metrics", "Subtype metrics"):
        for key in SCALAR_KEYS:
            qualified = f"{section}.{key}"
            if qualified not in baseline and qualified not in stagewise:
                continue
            b = _coerce_scalar(baseline.get(qualified, ""))
            s = _coerce_scalar(stagewise.get(qualified, ""))
            if b is None and s is None:
                continue
            delta = (s - b) if (b is not None and s is not None) else None
            better = ""
            if b is not None and s is not None:
                if abs(s - b) < 1e-6:
                    better = "tie"
                else:
                    # All these metrics are higher-is-better.
                    better = "stagewise" if s > b else "baseline"
            rows.append({
                "metric": qualified,
                "baseline": f"{b:.4f}" if b is not None else "n/a",
                "stagewise": f"{s:.4f}" if s is not None else "n/a",
                "delta(stagewise-baseline)": f"{delta:+.4f}" if delta is not None else "n/a",
                "winner": better,
            })
    return rows


def _per_class_rows(baseline, stagewise):
    """Compare per-class subtype F1 if both pipelines wrote them."""
    b = _coerce_list(baseline.get("Subtype metrics.f1_per_class", ""))
    s = _coerce_list(stagewise.get("Subtype metrics.f1_per_class", ""))
    if b is None or s is None:
        return []
    n = min(len(b), len(s))
    rows = []
    for i in range(n):
        bv, sv = float(b[i]), float(s[i])
        delta = sv - bv
        rows.append({
            "metric": f"Subtype f1_per_class[{i}]",
            "baseline": f"{bv:.4f}",
            "stagewise": f"{sv:.4f}",
            "delta(stagewise-baseline)": f"{delta:+.4f}",
            "winner": "tie" if abs(delta) < 1e-6 else ("stagewise" if delta > 0 else "baseline"),
        })
    return rows


# ------------------------------------------------------------
# Output Writers
# ------------------------------------------------------------

def _write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["metric", "baseline", "stagewise",
                                                "delta(stagewise-baseline)", "winner"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _write_markdown(rows, path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        fp.write(f"# {title}\n\n")
        fp.write("| Metric | Baseline (end-to-end) | Stagewise | Δ (stage−base) | Winner |\n")
        fp.write("|---|---:|---:|---:|---|\n")
        for r in rows:
            fp.write(f"| {r['metric']} | {r['baseline']} | {r['stagewise']} | "
                     f"{r['delta(stagewise-baseline)']} | {r['winner']} |\n")
        fp.write("\n")


# ------------------------------------------------------------
# Confusion Matrix Stitching
# ------------------------------------------------------------

def _stitch_confusion(baseline_dir: Path, stagewise_dir: Path, out_path: Path):
    """Side-by-side confusion_lineage.png comparison, if both exist."""
    try:
        from PIL import Image
    except ImportError:
        return False
    bp = baseline_dir / "confusion_lineage.png"
    sp = stagewise_dir / "confusion_lineage.png"
    if not (bp.exists() and sp.exists()):
        return False
    a = Image.open(bp).convert("RGB")
    b = Image.open(sp).convert("RGB")
    h = max(a.height, b.height)
    out = Image.new("RGB", (a.width + b.width + 20, h), (255, 255, 255))
    out.paste(a, (0, (h - a.height) // 2))
    out.paste(b, (a.width + 20, (h - b.height) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    return True


# ------------------------------------------------------------
# CLI & Main
# ------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Compare baseline vs stagewise evaluation outputs.")
    p.add_argument("--baseline-eval", type=str, required=True,
                   help="Directory with baseline run_evaluation.py outputs (must contain evaluation_summary.txt).")
    p.add_argument("--stagewise-eval", type=str, required=True,
                   help="Directory with hierarchical run_evaluation.py outputs.")
    p.add_argument("--output", type=str, required=True,
                   help="Output Markdown file path. A .csv with the same stem will be written next to it.")
    p.add_argument("--title", type=str, default="Pipeline comparison: baseline (E2E) vs stagewise")
    p.add_argument("--skip-per-class", action="store_true",
                   help="Skip the per-class subtype F1 comparison rows.")
    return p.parse_args()


def main():
    args = parse_args()
    baseline_dir = Path(args.baseline_eval).resolve()
    stagewise_dir = Path(args.stagewise_eval).resolve()
    out_md = Path(args.output).resolve()
    out_csv = out_md.with_suffix(".csv")

    baseline = _parse_summary(baseline_dir / "evaluation_summary.txt")
    stagewise = _parse_summary(stagewise_dir / "evaluation_summary.txt")

    rows = _scalar_rows(baseline, stagewise)
    if not args.skip_per_class:
        rows.extend(_per_class_rows(baseline, stagewise))

    if not rows:
        raise SystemExit("No comparable metrics found — check field names in the two summaries.")

    _write_markdown(rows, out_md, args.title)
    _write_csv(rows, out_csv)
    print(f"Wrote: {out_md}")
    print(f"Wrote: {out_csv}")

    cm_out = out_md.parent / f"{out_md.stem}_confusion_lineage_compare.png"
    if _stitch_confusion(baseline_dir, stagewise_dir, cm_out):
        print(f"Wrote: {cm_out}")


if __name__ == "__main__":
    main()
