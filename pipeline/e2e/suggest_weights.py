#!/usr/bin/env python3
"""Suggest training class weights from evaluation summary (+ optional PCA overlap scores)."""

import argparse
import ast
import csv
from pathlib import Path

from pipeline.lib import config


# ------------------------------------------------------------
# Summary / PCA Overlap
# ------------------------------------------------------------

def parse_summary(summary_path: Path):
    metrics = {}
    with summary_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.endswith(":"):
                continue
            if ": " not in line:
                continue
            key, value = line.split(": ", 1)
            metrics[key.strip()] = value.strip()

    if "f1_per_class" not in metrics or "support_per_class" not in metrics:
        raise ValueError("evaluation_summary.txt missing f1_per_class/support_per_class")

    try:
        f1_per_class = list(ast.literal_eval(metrics["f1_per_class"]))
        support_per_class = list(ast.literal_eval(metrics["support_per_class"]))
    except Exception as exc:
        raise ValueError(f"Failed to parse list fields in summary: {exc}") from exc

    if len(f1_per_class) != len(support_per_class):
        raise ValueError("f1_per_class and support_per_class length mismatch")

    return f1_per_class, support_per_class


def load_pca_overlap(path: Path):
    """Read optional CSV with columns: class,overlap where overlap in [0,1]."""
    if path is None:
        return {}

    overlap = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "class" not in reader.fieldnames or "overlap" not in reader.fieldnames:
            raise ValueError("PCA overlap CSV must contain headers: class,overlap")
        for row in reader:
            cls = row["class"].strip()
            try:
                val = float(row["overlap"])
            except ValueError as exc:
                raise ValueError(f"Invalid overlap for class {cls}: {row['overlap']}") from exc
            overlap[cls] = max(0.0, min(1.0, val))
    return overlap


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------

def clip(x, lo, hi):
    return max(lo, min(hi, x))


def canonical_to_flag_name(subtype_name: str):
    s = subtype_name.lower()
    s = s.replace("+", "")
    s = s.replace("_", "-")
    return s


# ------------------------------------------------------------
# Suggest Weights
# ------------------------------------------------------------

def suggest_weights(class_names, f1_per_class, support_per_class, pca_overlap, target_f1=0.7):
    supports = [max(1.0, float(s)) for s in support_per_class]
    median_support = sorted(supports)[len(supports) // 2]

    raw_weights = {}
    for cls, f1, sup in zip(class_names, f1_per_class, supports):
        imbalance = (median_support / sup) ** 0.5
        f1_gap = max(0.0, target_f1 - float(f1))
        perf_boost = 1.0 + 0.6 * f1_gap
        overlap_boost = 1.0 + 0.8 * pca_overlap.get(cls, 0.0)
        w = imbalance * perf_boost * overlap_boost
        raw_weights[cls] = clip(w, 0.8, 3.0)

    mean_w = sum(raw_weights.values()) / len(raw_weights)
    normalized = {k: clip(v / mean_w, 0.8, 3.0) for k, v in raw_weights.items()}
    return normalized


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Suggest --weight-* flags from evaluation summary.")
    parser.add_argument("--summary", required=True, help="Path to evaluation_summary.txt")
    parser.add_argument("--pca-overlap", default=None, help="Optional CSV path with columns: class,overlap")
    parser.add_argument(
        "--class-names",
        default=None,
        help="Optional comma-separated class names matching f1/support order in summary",
    )
    parser.add_argument("--target-f1", type=float, default=0.7, help="Target F1 threshold for performance boost")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    f1_per_class, support_per_class = parse_summary(summary_path)

    if args.class_names:
        class_names = [x.strip() for x in args.class_names.split(",") if x.strip()]
    else:
        all_subtypes = [s for lin in config.LINEAGES for s in config.SUBTYPE_MAP[lin]]
        if len(f1_per_class) != len(all_subtypes):
            raise ValueError(
                "Cannot infer class names automatically: summary has "
                f"{len(f1_per_class)} classes, but config has {len(all_subtypes)}. "
                "Please pass --class-names in the same order as f1_per_class."
            )
        class_names = all_subtypes

    if len(class_names) != len(f1_per_class):
        raise ValueError("class-names count must match f1_per_class length")

    pca_overlap = load_pca_overlap(Path(args.pca_overlap)) if args.pca_overlap else {}
    weights = suggest_weights(
        class_names=class_names,
        f1_per_class=f1_per_class,
        support_per_class=support_per_class,
        pca_overlap=pca_overlap,
        target_f1=args.target_f1,
    )

    immune_set = set(config.SUBTYPE_MAP["Immune"])
    immune_f1 = [f for name, f in zip(class_names, f1_per_class) if name in immune_set]
    nonimmune_f1 = [f for name, f in zip(class_names, f1_per_class) if name not in immune_set]

    immune_weight = 1.0
    if immune_f1 and nonimmune_f1:
        gap = max(0.0, (sum(nonimmune_f1) / len(nonimmune_f1)) - (sum(immune_f1) / len(immune_f1)))
        immune_weight = clip(1.0 + 1.2 * gap, 1.0, 2.0)

    print("Suggested subtype weights:")
    for name in class_names:
        f1 = f1_per_class[class_names.index(name)]
        sup = support_per_class[class_names.index(name)]
        print(f"  {name:24s} weight={weights[name]:.3f}  f1={f1:.3f}  support={sup}")

    print("\nSuggested training flags:")
    print(f"  --immune-weight {immune_weight:.3f}")
    for name in class_names:
        if name in config.HYBRID_SUBTYPES:
            continue
        flag = canonical_to_flag_name(name)
        print(f"  --weight-{flag} {weights[name]:.3f}")

    print("\nSingle-line fragment:")
    parts = [f"--immune-weight {immune_weight:.3f}"]
    for name in class_names:
        if name in config.HYBRID_SUBTYPES:
            continue
        parts.append(f"--weight-{canonical_to_flag_name(name)} {weights[name]:.3f}")
    print(" ".join(parts))


if __name__ == "__main__":
    main()
