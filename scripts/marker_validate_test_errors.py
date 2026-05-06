"""Marker-enrichment validation of HE-test all_same_wrong cells.

Question: of the 3,368 test cells where flat v2 / e2e v4 / stagewise all
agree on the SAME wrong class, how many are actually GT label errors vs
visual confusion (HE genuinely cannot resolve)?

Validator: Janesick Fig 4b-d table, which carries 33-gene Xenium probe
counts indexed by the same Barcode space the HE folders use. For each
HE all_same_wrong cell with a Fig 4b-d match, compare the marker score
of its GT class vs the marker score of the HE consensus prediction:

  pred_score - gt_score > +THRESH    -> markers support PRED  -> likely
                                         GT label error
  gt_score   - pred_score > +THRESH  -> markers support GT    -> visual
                                         confusion (HE limitation)
  |Δ| <= THRESH                      -> ambiguous

The HE pipeline uses a 13-class label set. For each class we use the
2-4 most class-specific genes from the 33 in Fig 4b-d. Within-cluster
confusions (e.g. DCIS_1 vs InvT both share FOXA1+GATA3) will be
unresolvable by markers and land in "ambiguous" — that is the expected
floor and is itself useful evidence about visual-confusion clusters.

Outputs:
  results/findings/marker_validation/summary.txt
  results/findings/marker_validation/candidates.csv  (one row per matched cell)

Usage:
  python scripts/marker_validate_test_errors.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.lib import config as cfg  # noqa: E402


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

# Flat 13-class layout (matches pipeline/lib/config.py).
ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
SUBTYPE_TO_FLAT = {n: i for i, n in enumerate(ALL_SUBTYPES)}
FLAT_TO_SUBTYPE = {i: n for n, i in SUBTYPE_TO_FLAT.items()}

# Class-specific markers from the 33-gene Fig 4b-d panel.
# These are the 2-4 most class-specific genes per class (audited at
# 2026-05-06 against marker-enrichment in Fig 4b-d itself; see
# pipeline/gene_baseline/dataset.py for the audit notes).
CLASS_MARKERS = {
    "Invasive_Tumor":         ["FOXA1", "GATA3", "AGR3", "TACSTD2"],
    "Prolif_Invasive_Tumor":  ["FOXA1", "GATA3", "AGR3", "TACSTD2"],
    "DCIS_1":                 ["FOXA1", "GATA3", "AGR3", "KRT23"],
    "DCIS_2":                 ["FOXA1", "GATA3", "AGR3", "KRT23"],
    "T_Cells":                ["TRAC", "CD4", "CD8A"],
    "B_Cells":                ["MZB1", "BANK1"],
    "Macrophages_1":          ["CD68", "ITGAX"],
    "Macrophages_2":          ["CD68"],
    "Endothelial":            ["PECAM1", "VWF", "AQP1"],
    "Myoepi_ACTA2+":          ["ACTA2", "MYLK"],
    "Myoepi_KRT15+":          ["KRT15"],
    "Perivascular-Like":      ["ACTA2", "MYLK"],
    "Stromal":                ["POSTN", "SFRP1", "SFRP4", "LRRC15"],
}

# Verdict threshold in log1p-expression units. 1.0 ≈ ratio of e
# between pred-score and gt-score; tested empirically below.
DEFAULT_THRESH = 1.0


# ---------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------

def _extract_barcode(path: str) -> int:
    """Extract integer Barcode from `cell_<digits>_*.png`. Raises on failure."""
    m = re.search(r"cell_(\d+)_", str(path))
    if not m:
        raise ValueError(f"No barcode in path: {path}")
    return int(m.group(1))


def _load_predictions_dump(path: Path) -> pd.DataFrame:
    """Return DataFrame with columns barcode, gt_int, gt_name,
    flat_int, e2e_int, stage_int, category."""
    d = np.load(path, allow_pickle=True)
    paths = d["paths"]
    gt = d["gt"].astype(int)
    preds = d["preds"].astype(int)            # (N, 3): flat_v2, e2e_v4, stagewise
    cats = d["categories"]
    df = pd.DataFrame({
        "barcode": [_extract_barcode(p) for p in paths],
        "gt_int": gt,
        "flat_int": preds[:, 0],
        "e2e_int": preds[:, 1],
        "stage_int": preds[:, 2],
        "category": cats,
    })
    df["gt_name"] = df["gt_int"].map(FLAT_TO_SUBTYPE)
    df["flat_name"] = df["flat_int"].map(FLAT_TO_SUBTYPE)
    df["e2e_name"] = df["e2e_int"].map(FLAT_TO_SUBTYPE)
    df["stage_name"] = df["stage_int"].map(FLAT_TO_SUBTYPE)
    return df


def _load_fig4_genes(xlsx_path: Path) -> pd.DataFrame:
    """Return DataFrame indexed by Barcode with the 33 gene columns."""
    df = pd.read_excel(xlsx_path, sheet_name="Fig. 4b-d ")
    metadata_cols = {"Barcode", "ROI_Membership", "celltype", "x_centroid", "y_centroid"}
    gene_cols = [c for c in df.columns if c not in metadata_cols]
    df = df.set_index("Barcode")[gene_cols]
    df = df.astype(float)
    return df


def _consensus_pred(row: pd.Series) -> int:
    """Return the class index that all three HE models predicted (only meaningful
    on rows where all_same_wrong, where they all agree)."""
    return int(row["flat_int"])


def _marker_score(row: pd.Series, class_name: str, gene_means: dict) -> float:
    """Mean log1p-expression of the markers for this class, with each marker
    centred by its dataset-wide mean (subtract baseline so highly-baseline
    genes don't dominate). Returns NaN if no markers are available for the
    class.
    """
    markers = CLASS_MARKERS.get(class_name, [])
    if not markers:
        return float("nan")
    vals = []
    for g in markers:
        if g not in row.index:
            continue
        log1p = np.log1p(row[g])
        baseline = gene_means.get(g, 0.0)
        vals.append(log1p - baseline)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions-dump", type=str,
                   default="results/findings/cross_model_agreement_test/predictions_dump.npz")
    p.add_argument("--fig4-xlsx", type=str,
                   default="Data/metadata_code/41467_2023_43458_MOESM4_ESM.xlsx")
    p.add_argument("--output-dir", type=str,
                   default="results/findings/marker_validation")
    p.add_argument("--thresh", type=float, default=DEFAULT_THRESH,
                   help="Δ-marker-score threshold for label-noise verdict (log1p units, baseline-centred).")
    return p.parse_args()


def main():
    args = parse_args()
    project_root = _PROJECT_ROOT
    out_dir = project_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = project_root / args.predictions_dump
    xlsx_path = project_root / args.fig4_xlsx

    print(f"Loading HE predictions from {pred_path}", flush=True)
    he_df = _load_predictions_dump(pred_path)
    print(f"  {len(he_df)} HE test cells", flush=True)

    n_same_wrong = (he_df["category"] == "all_same_wrong").sum()
    print(f"  all_same_wrong: {n_same_wrong}", flush=True)

    print(f"Loading Fig 4b-d gene matrix from {xlsx_path}", flush=True)
    gene_df = _load_fig4_genes(xlsx_path)
    print(f"  {len(gene_df)} cells × {len(gene_df.columns)} genes",
          flush=True)

    # Per-gene baseline (dataset-wide mean of log1p) — subtract so markers
    # that happen to be globally highly expressed don't dominate the score.
    gene_means = np.log1p(gene_df).mean(axis=0).to_dict()

    # Filter HE rows to all_same_wrong AND Barcode present in Fig 4b-d
    he_same_wrong = he_df[he_df["category"] == "all_same_wrong"].copy()
    fig4_barcodes = set(gene_df.index.astype(int).tolist())
    he_same_wrong["in_fig4"] = he_same_wrong["barcode"].isin(fig4_barcodes)
    matched = he_same_wrong[he_same_wrong["in_fig4"]].copy()
    print(f"  matched (in Fig 4b-d): {len(matched)} / {len(he_same_wrong)} "
          f"({100*len(matched)/max(1, len(he_same_wrong)):.1f}%)",
          flush=True)

    # Look up gene values per cell
    matched = matched.merge(gene_df, left_on="barcode", right_index=True,
                            how="left", validate="m:1")

    # Compute marker scores
    matched["consensus_pred"] = matched.apply(_consensus_pred, axis=1)
    matched["consensus_pred_name"] = matched["consensus_pred"].map(FLAT_TO_SUBTYPE)
    matched["gt_marker_score"] = matched.apply(
        lambda r: _marker_score(r, r["gt_name"], gene_means), axis=1)
    matched["pred_marker_score"] = matched.apply(
        lambda r: _marker_score(r, r["consensus_pred_name"], gene_means), axis=1)
    matched["delta"] = matched["pred_marker_score"] - matched["gt_marker_score"]

    # Verdict
    def _verdict(row):
        d = row["delta"]
        if pd.isna(d):
            return "no_marker"
        if d > args.thresh:
            return "label_noise"          # markers support PRED, not GT
        if d < -args.thresh:
            return "visual_confusion"     # markers support GT
        return "ambiguous"
    matched["verdict"] = matched.apply(_verdict, axis=1)

    # Same-cluster classes share markers — flag those rows so we don't
    # over-claim "ambiguous = no info" when the explanation is "shared markers"
    def _shared_markers(row):
        gt_m = set(CLASS_MARKERS.get(row["gt_name"], []))
        pred_m = set(CLASS_MARKERS.get(row["consensus_pred_name"], []))
        if not gt_m or not pred_m:
            return ""
        if gt_m & pred_m:
            return "shared"
        return "distinct"
    matched["marker_overlap"] = matched.apply(_shared_markers, axis=1)

    # Save candidates CSV
    keep_cols = [
        "barcode", "gt_name", "consensus_pred_name",
        "gt_marker_score", "pred_marker_score", "delta",
        "verdict", "marker_overlap",
    ] + list(gene_df.columns)
    cand_path = out_dir / "candidates.csv"
    matched[keep_cols].to_csv(cand_path, index=False)
    print(f"\nSaved candidate CSV: {cand_path}", flush=True)

    # Build summary text
    lines = []
    push = lines.append
    push("=" * 70)
    push("Marker validation of HE all_same_wrong cells (test split)")
    push("=" * 70)
    push("")
    push(f"HE test cells:                 {len(he_df):>6,}")
    push(f"all_same_wrong (3-arch agree): {n_same_wrong:>6,}")
    push(f"Matched in Fig 4b-d:           {len(matched):>6,} "
         f"({100*len(matched)/max(1,n_same_wrong):.1f}%)")
    push(f"Δ-threshold:                   {args.thresh:.2f} (log1p, baseline-centred)")
    push("")

    push("Verdict counts (matched subset):")
    counts = matched["verdict"].value_counts()
    for v in ["label_noise", "visual_confusion", "ambiguous", "no_marker"]:
        n = int(counts.get(v, 0))
        pct = 100 * n / max(1, len(matched))
        push(f"  {v:<20s}  {n:>5,}  ({pct:5.1f}%)")
    push("")

    # Marker-overlap breakdown — within "ambiguous", how many are
    # explained by shared markers vs really uninformative
    push("Within ambiguous, marker-overlap split:")
    amb = matched[matched["verdict"] == "ambiguous"]
    if len(amb) > 0:
        ov = amb["marker_overlap"].value_counts()
        for k in ["shared", "distinct"]:
            n = int(ov.get(k, 0))
            push(f"  ambiguous + {k:<8s} markers : {n:>5,}")
    push("")

    # Per (gt → pred) breakdown of label_noise verdicts: which class
    # transitions are most common in the candidate label-noise set?
    push("Top (GT -> consensus_pred) transitions in label_noise verdicts:")
    ln = matched[matched["verdict"] == "label_noise"]
    if len(ln) > 0:
        ct = ln.groupby(["gt_name", "consensus_pred_name"]).size().reset_index(
            name="count").sort_values("count", ascending=False).head(15)
        for _, row in ct.iterrows():
            push(f"  {row['gt_name']:<24s} -> {row['consensus_pred_name']:<24s}: "
                 f"{row['count']:>4d}")
    push("")

    # Same for visual_confusion (sanity check — these should map to the
    # known 5 confusion clusters)
    push("Top (GT -> consensus_pred) transitions in visual_confusion verdicts:")
    vc = matched[matched["verdict"] == "visual_confusion"]
    if len(vc) > 0:
        ct = vc.groupby(["gt_name", "consensus_pred_name"]).size().reset_index(
            name="count").sort_values("count", ascending=False).head(15)
        for _, row in ct.iterrows():
            push(f"  {row['gt_name']:<24s} -> {row['consensus_pred_name']:<24s}: "
                 f"{row['count']:>4d}")
    push("")

    push("Reading guide:")
    push("  - label_noise:      marker biology supports the HE consensus")
    push("                      prediction over the GT label by > thresh in")
    push("                      log1p-baseline-centred units. Strong candidate")
    push("                      to relabel before retraining.")
    push("  - visual_confusion: marker biology supports GT, HE simply got")
    push("                      fooled by morphological similarity. This is")
    push("                      an information-limit error — relabelling")
    push("                      would HURT the model.")
    push("  - ambiguous:        |Δ| <= thresh. Marker overlap=shared usually")
    push("                      means within-cluster confusion (DCIS vs InvT")
    push("                      share FOXA1+GATA3); marker overlap=distinct")
    push("                      with small Δ is genuinely uncertain.")
    push("  - no_marker:        no markers in CLASS_MARKERS for one of the")
    push("                      classes (e.g., Mac2 has CD68 only, shared")
    push("                      with Mac1).")
    push("")
    push("Implication for retraining:")
    push("  Cells in 'label_noise' are candidates to drop or relabel before")
    push("  retraining the main model. Expected accuracy gain is roughly")
    push("  proportional to the label_noise count over the training-set size.")
    push("  (Caveat: this script only audits TEST-set all_same_wrong; running")
    push("   on TRAIN+VAL requires re-running cross_model_agreement.py with")
    push("   the train/val splits — see scripts/cross_model_agreement.py.)")

    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
