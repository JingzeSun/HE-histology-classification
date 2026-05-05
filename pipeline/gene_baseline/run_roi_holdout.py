"""Leave-one-ROI-out cross-validation for gene_baseline (Plan A robustness).

Loops over the 9 Janesick ROIs (`InvasiveA`, `DCIS1A..DCIS1E`, `DCIS2A..DCIS2C`)
in `Fig. 4b-d`. For each ROI, trains on the remaining 8 ROIs (with an internal
spatial-tile-held-out val set) and evaluates on the held-out ROI as test.
Aggregates the 9 fold metrics into mean ± std.

Stricter generalisation check than spatial-tile alone — ROIs are biological
sub-regions of the tumour (DCIS1, DCIS2, Invasive), so cross-ROI generalisation
approximates cross-tissue-microenvironment generalisation.

Skips training when an existing best_checkpoint.pt is found in the per-ROI
output directory, so re-runs are cheap.

Usage:
    python -m pipeline.gene_baseline.run_roi_holdout \\
        --variant marker \\
        --epochs 30 --batch-size 256 --lr 1e-3 \\
        --output-base saved_models/gene_baseline/marker_roi \\
        --results-base results/gene_baseline/marker_roi
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from pipeline.gene_baseline.run_multiseed import (  # noqa: E402
    METRIC_KEYS,
    parse_metrics,
)


# 9 ROIs in the Fig 4b-d sheet (verified 2026-05-06).
DEFAULT_ROIS = [
    "InvasiveA",
    "DCIS1A", "DCIS1B", "DCIS1C", "DCIS1D", "DCIS1E",
    "DCIS2A", "DCIS2B", "DCIS2C",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--variant", choices=["marker", "full"], default="marker")
    p.add_argument("--rois", nargs="+", default=DEFAULT_ROIS,
                   help="ROIs to iterate over (each becomes the test fold once).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42,
                   help="Single seed for the within-pool train/val split. "
                        "(The test ROI is the variable across folds, not seed.)")
    p.add_argument("--output-base", required=True,
                   help="Base directory for per-ROI checkpoints.")
    p.add_argument("--results-base", required=True,
                   help="Base directory for per-ROI eval outputs.")
    return p.parse_args()


def run_subprocess(cmd: List[str]) -> None:
    print(f"\n+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    output_base = Path(args.output_base)
    results_base = Path(args.results_base)
    output_base.mkdir(parents=True, exist_ok=True)
    results_base.mkdir(parents=True, exist_ok=True)

    all_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    for roi in args.rois:
        ckpt_dir = output_base / f"holdout_{roi}"
        eval_dir = results_base / f"holdout_{roi}"
        ckpt_path = ckpt_dir / "best_checkpoint.pt"

        if ckpt_path.exists():
            print(f"\n=== ROI={roi}: ckpt exists, skipping training ===")
        else:
            print(f"\n=== Training (test ROI = {roi}) ===", flush=True)
            run_subprocess([
                sys.executable, "-m", "pipeline.gene_baseline.run_train",
                "--variant", args.variant,
                "--split-mode", "roi-holdout",
                "--test-roi", roi,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--lr", str(args.lr),
                "--seed", str(args.seed),
                "--output-dir", str(ckpt_dir),
            ])

        print(f"\n=== Evaluating on held-out ROI={roi} ===", flush=True)
        run_subprocess([
            sys.executable, "-m", "pipeline.gene_baseline.run_eval",
            "--weights", str(ckpt_path),
            "--split", "test",
            "--save-dir", str(eval_dir),
            "--seed", str(args.seed),
            # split_mode + test_roi auto-restored from checkpoint
        ])

        metrics = parse_metrics(eval_dir / "evaluation_summary.txt")
        all_metrics[roi] = metrics
        print(f"  parsed: {metrics}")

    print("\n=== Aggregate across 9 ROI folds ===")
    aggregate: Dict[str, Dict[str, object]] = {}
    for k in METRIC_KEYS:
        vals = [m[k] for m in all_metrics.values() if m.get(k) is not None]
        if not vals:
            aggregate[k] = {"mean": None, "std": None, "values": []}
            continue
        aggregate[k] = {
            "mean":   float(np.mean(vals)),
            "std":    float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": vals,
            "n":      len(vals),
        }
        print(f"  {k:30s}  {aggregate[k]['mean']:.4f} ± {aggregate[k]['std']:.4f}  "
              f"(n={aggregate[k]['n']})")

    out_path = results_base / "roi_holdout_summary.json"
    out_path.write_text(
        json.dumps({
            "variant":   args.variant,
            "rois":      args.rois,
            "seed":      args.seed,
            "per_roi":   all_metrics,
            "aggregate": aggregate,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
