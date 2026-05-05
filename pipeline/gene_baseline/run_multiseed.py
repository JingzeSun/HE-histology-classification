"""Multi-seed evaluation for gene_baseline (Plan A robustness check).

Runs train + eval across multiple spatial-split seeds and reports
mean ± std for the key metrics. Skips training when an existing
best_checkpoint.pt is found in the per-seed directory.

Usage:
    python -m pipeline.gene_baseline.run_multiseed \
        --variant marker \
        --seeds 0 1 42 100 2024 \
        --epochs 30 --batch-size 256 --lr 1e-3 \
        --output-base saved_models/gene_baseline/marker_seeds \
        --results-base results/gene_baseline/marker_seeds
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

METRIC_KEYS = (
    "lineage_macro_f1",
    "lineage_balanced_acc",
    "lineage_top2_acc",
    "subtype_macro_f1",
    "hierarchical_acc",
    "lineage_acc",
    "subtype_acc",
    "ece",
)


def _section_lookup(text: str) -> Dict[str, List[str]]:
    """Group lines by their section header (e.g. 'Lineage metrics:').
    `macro_f1` appears under both Lineage and Subtype, so a section-aware
    lookup is required to disambiguate."""
    sections: Dict[str, List[str]] = {"_preamble": []}
    current = "_preamble"
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.endswith("metrics:"):
            current = stripped[:-1].strip().lower()  # "Lineage metrics" -> "lineage metrics"
            sections[current] = []
        else:
            sections[current].append(raw)
    return sections


def _scalar(lines: List[str], key: str) -> Optional[float]:
    for line in lines:
        m = re.match(rf"^\s*{re.escape(key)}\s*:\s*([0-9.eE+-]+)\s*$", line)
        if m:
            return float(m.group(1))
    return None

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["marker","full"], default="marker")
    p.add_argument("--seeds", type=int, nargs="+", default=[0,1,42,100,2024])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--split", choices=["val","test"], default="test")
    p.add_argument("--output-base", required=True)
    p.add_argument("--results-base", required=True)
    return p.parse_args()

def parse_metrics(p: Path) -> Dict[str, Optional[float]]:
    text = p.read_text(encoding="utf-8")
    sections = _section_lookup(text)
    lin = sections.get("lineage metrics", [])
    sub = sections.get("subtype metrics", [])
    hi = sections.get("hierarchical metrics", [])

    out: Dict[str, Optional[float]] = dict.fromkeys(METRIC_KEYS, None)
    out["lineage_macro_f1"]    = _scalar(lin, "macro_f1")
    out["lineage_balanced_acc"] = _scalar(lin, "balanced_accuracy")
    out["lineage_top2_acc"]    = _scalar(lin, "top2_accuracy")
    out["subtype_macro_f1"]    = _scalar(sub, "macro_f1")
    out["hierarchical_acc"]    = _scalar(hi, "hierarchical_accuracy")
    out["lineage_acc"]         = _scalar(hi, "lineage_acc")
    out["subtype_acc"]         = _scalar(hi, "subtype_acc")
    # ECE is a top-level line, not under a "metrics:" header.
    m = re.search(r"^ECE\s*:\s*([0-9.eE+-]+)", text, re.M)
    out["ece"] = float(m.group(1)) if m else None
    return out

def run_sub(cmd: List[str]):
    print(f"\n+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def main():
    args = parse_args()
    out_base = Path(args.output_base); res_base = Path(args.results_base)
    out_base.mkdir(parents=True, exist_ok=True); res_base.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for seed in args.seeds:
        ckpt_dir = out_base / f"seed_{seed}"; eval_dir = res_base / f"seed_{seed}"
        ckpt = ckpt_dir / "best_checkpoint.pt"
        if ckpt.exists():
            print(f"\n=== seed={seed}: skip training (ckpt exists) ===")
        else:
            print(f"\n=== Training seed={seed} ===", flush=True)
            run_sub([sys.executable, "-m", "pipeline.gene_baseline.run_train",
                     "--variant", args.variant, "--epochs", str(args.epochs),
                     "--batch-size", str(args.batch_size), "--lr", str(args.lr),
                     "--seed", str(seed), "--output-dir", str(ckpt_dir)])
        print(f"\n=== Eval seed={seed} on {args.split} ===", flush=True)
        run_sub([sys.executable, "-m", "pipeline.gene_baseline.run_eval",
                 "--weights", str(ckpt), "--split", args.split,
                 "--save-dir", str(eval_dir), "--seed", str(seed)])
        all_metrics[seed] = parse_metrics(eval_dir / "evaluation_summary.txt")
        print(f"  parsed: {all_metrics[seed]}")
    print("\n=== Aggregate ===")
    agg = {}
    for k in METRIC_KEYS:
        vals = [m[k] for m in all_metrics.values() if m.get(k) is not None]
        if not vals:
            agg[k] = {"mean": None, "std": None, "values": []}
            continue
        agg[k] = {"mean": float(np.mean(vals)),
                  "std": float(np.std(vals, ddof=1)) if len(vals)>1 else 0.0,
                  "values": vals, "n": len(vals)}
        print(f"  {k:30s}  {agg[k]['mean']:.4f} ± {agg[k]['std']:.4f}  (n={agg[k]['n']})")
    out_path = res_base / "multiseed_summary.json"
    out_path.write_text(json.dumps({"variant": args.variant, "seeds": args.seeds,
        "split": args.split, "per_seed": all_metrics, "aggregate": agg}, indent=2),
        encoding="utf-8")
    print(f"\nSaved {out_path}")

if __name__ == "__main__":
    main()
