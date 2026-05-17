"""Cross-model agreement analysis from pre-dumped per-cell predictions.

Replaces the inference logic in `scripts/cross_model_agreement.py` for the
case where each model has already saved its per-cell predictions via the
`--predictions-out` flag added to:

    pipeline/stagewise/e2e_test.py   (run_evaluation.py wrapper passes it through)
    pipeline/flat/run_evaluation.py
    pipeline/e2e/run_evaluation.py

Each input NPZ must contain three arrays of equal length:

    paths  : array of cell crop filepaths (object dtype)
    gt     : int64, flat 13-class ground-truth label
    preds  : int64, flat 13-class predicted label

Cells are aligned across models by parsing 'cell_<N>_' from each filepath.
Only the intersection of cells across all models is analysed.

Output (in --output-dir):

    agreement_per_class.csv   — per-class breakdown, drop-in replacement
                                 for the CSV consumed by
                                 scripts/plot_consultation_figures.py
    agreement_summary.txt     — human-readable summary

Usage:

    python scripts/agreement_from_npz.py \\
        --inputs results/.../flat_preds.npz \\
                 results/.../phikon_preds.npz \\
                 results/.../stagewise_preds.npz \\
        --names  flat_v2 phikon_ema stagewise_8L1 \\
        --output-dir results/findings/cross_model_agreement_test_v2
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.lib import config as cfg  # noqa: E402

ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]

CELL_ID_RE = re.compile(r"cell_(\d+)_")


def _cell_id_of(p: str) -> "int | None":
    m = CELL_ID_RE.search(Path(p).name)
    return int(m.group(1)) if m else None


def _categorise(gt: int, preds: np.ndarray) -> str:
    correct = preds == gt
    if correct.all():
        return "all_correct"
    if correct.any():
        return "partial_agreement"
    if (preds == preds[0]).all():
        return "all_same_wrong"
    return "all_disagree_wrong"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True,
                   help="N (>=2) NPZ files saved by --predictions-out.")
    p.add_argument("--names", nargs="+", default=None,
                   help="Short labels for each input (default: NPZ file stem).")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.inputs) < 2:
        raise SystemExit("Need at least 2 prediction dumps.")
    if args.names is None:
        args.names = [Path(p).stem for p in args.inputs]
    if len(args.names) != len(args.inputs):
        raise SystemExit("--names count must match --inputs count.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_model: dict[str, dict[int, tuple[str, int, int]]] = {}
    for name, fp in zip(args.names, args.inputs):
        data = np.load(fp, allow_pickle=True)
        paths = data["paths"]
        gt = data["gt"]
        preds = data["preds"]
        if len(paths) != len(gt) or len(paths) != len(preds):
            raise ValueError(f"{fp}: paths/gt/preds length mismatch.")
        keyed: dict[int, tuple[str, int, int]] = {}
        for i, raw in enumerate(paths):
            cid = _cell_id_of(str(raw))
            if cid is None:
                continue
            keyed[cid] = (str(raw), int(gt[i]), int(preds[i]))
        per_model[name] = keyed
        print(f"  {name}: {len(keyed)} cells keyed by cell_id  ({fp})",
              file=sys.stderr)

    common_ids = sorted(set.intersection(*(set(d.keys()) for d in per_model.values())))
    if not common_ids:
        raise RuntimeError(
            "No common cell_ids across inputs — paths lack 'cell_<N>_' pattern "
            "or the underlying splits really do differ."
        )
    print(f"\nIntersection of cells across {len(per_model)} models: {len(common_ids)}",
          file=sys.stderr)

    n = len(common_ids)
    gt_aligned = np.empty(n, dtype=np.int64)
    pred_aligned = np.empty((n, len(args.names)), dtype=np.int64)
    all_paths = []
    for j, cid in enumerate(common_ids):
        first = per_model[args.names[0]][cid]
        all_paths.append(first[0])
        gt_aligned[j] = first[1]
        for m_idx, name in enumerate(args.names):
            path_j, gt_ij, pred_ij = per_model[name][cid]
            pred_aligned[j, m_idx] = pred_ij
            if gt_ij != gt_aligned[j]:
                raise AssertionError(
                    f"GT mismatch for cell_{cid} between {args.names[0]} "
                    f"({gt_aligned[j]}) and {name} ({gt_ij})"
                )

    categories = np.array([_categorise(gt_aligned[i], pred_aligned[i]) for i in range(n)])
    counts = {c: int((categories == c).sum()) for c in
              ("all_correct", "all_same_wrong", "partial_agreement", "all_disagree_wrong")}
    total = n

    per_class_rows = []
    for c_idx, name in enumerate(ALL_SUBTYPES):
        mask = gt_aligned == c_idx
        n_c = int(mask.sum())
        if n_c == 0:
            continue
        sub_cat = categories[mask]
        n_correct = int((sub_cat == "all_correct").sum())
        n_same = int((sub_cat == "all_same_wrong").sum())
        n_part = int((sub_cat == "partial_agreement").sum())
        n_dis = int((sub_cat == "all_disagree_wrong").sum())
        per_class_rows.append({
            "class": name, "n": n_c,
            "all_correct": n_correct,
            "all_same_wrong": n_same,
            "partial_agreement": n_part,
            "all_disagree_wrong": n_dis,
            "ambiguity_rate": (n_same + n_dis) / max(1, n_c),
        })

    csv_path = out_dir / "agreement_per_class.csv"
    with csv_path.open("w", encoding="utf-8") as fp:
        fp.write("class,n,all_correct,all_same_wrong,partial_agreement,all_disagree_wrong,ambiguity_rate\n")
        for row in per_class_rows:
            fp.write(f"{row['class']},{row['n']},{row['all_correct']},{row['all_same_wrong']},"
                     f"{row['partial_agreement']},{row['all_disagree_wrong']},{row['ambiguity_rate']:.4f}\n")
    print(f"Saved {csv_path}", file=sys.stderr)

    lines = []
    lines.append("=" * 78)
    lines.append(f"Cross-Model Agreement Analysis  ({len(args.names)} models)")
    lines.append(f"Models: {args.names}")
    lines.append(f"Total samples: {total}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Aggregate categories:")
    for c, count in counts.items():
        lines.append(f"  {c:<22s}: {count:>6d}  ({100.0 * count / total:>5.2f} %)")
    lines.append("")
    irr = (counts["all_same_wrong"] + counts["all_disagree_wrong"]) / total
    irr_strict = counts["all_same_wrong"] / total
    lines.append("Irreducible error lower bound (loose, all_same_wrong + all_disagree_wrong):")
    lines.append(f"  {irr*100:.2f} % of cells are wrong on EVERY model — no architecture/loss tuning can fix.")
    lines.append("")
    lines.append("Irreducible error lower bound (strict, all_same_wrong only):")
    lines.append(f"  {irr_strict*100:.2f} % of cells are confidently mis-classed by ALL models to the SAME wrong class.")
    lines.append("")
    lines.append("Per-class ambiguity (sorted by ambiguity rate):")
    lines.append(f"  {'class':<25s} {'n':>6s}  {'all_correct':>11s}  {'same_wrong':>11s}  {'disagree':>10s}  {'ambig_rate':>10s}")
    for row in sorted(per_class_rows, key=lambda r: -r["ambiguity_rate"]):
        lines.append(f"  {row['class']:<25s} {row['n']:>6d}  "
                     f"{row['all_correct']:>11d}  {row['all_same_wrong']:>11d}  "
                     f"{row['all_disagree_wrong']:>10d}  {row['ambiguity_rate']*100:>9.2f}%")

    report = "\n".join(lines)
    print(report)
    txt_path = out_dir / "agreement_summary.txt"
    txt_path.write_text(report, encoding="utf-8")
    print(f"\nSaved {txt_path}", file=sys.stderr)

    np.savez(
        out_dir / "predictions_dump.npz",
        paths=np.array(all_paths, dtype=object),
        gt=gt_aligned,
        preds=pred_aligned,
        model_names=np.array(args.names, dtype=object),
        categories=categories.astype("<U22"),
    )
    print(f"Saved {out_dir / 'predictions_dump.npz'}", file=sys.stderr)


if __name__ == "__main__":
    main()
