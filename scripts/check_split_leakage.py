"""Cross-pipeline split leakage check.

Question we are answering
-------------------------
Stagewise reports test n=25,276 while flat / e2e report test n=20,142.
Both pipelines call the same `_split_indices_spatial(seed=42, tile_size=1024,
0.7/0.15/0.15)`, so in theory their tile-level partitions are byte-identical.
The size mismatch therefore comes from one of:

  (a) Data/ has grown since flat / e2e were trained (more cells in the same
      tiles -> larger test set when stagewise re-scanned later).
  (b) Some cells were removed or relabelled.
  (c) A configuration knob (seed, tile_size, fractions, exclusion rules)
      drifted between pipelines.

This script tells us which:

  * regenerates the flat / e2e split on the *current* Data/ (using the same
    `build_loaders`-equivalent logic),
  * loads the stagewise `splits/{train,val,test}.csv` materialised by
    `pipeline/stagewise/split.py`,
  * cross-tabulates cells by `extract_cell_id(image_path)`.

Output
------
For each direction (stagewise -> flat/e2e and reverse) we report:

  test ∩ test   - the shared test cells (apples-to-apples set we can
                   actually use for the head-to-head comparison)
  test ∩ train  - LEAKAGE: cells the other pipeline trained on
  test ∩ val    - LEAKAGE: cells the other pipeline did model selection on

Plus a label-consistency check on cells that appear in both pipelines'
indexes (same cell, different `class_name` -> a relabelling event).

Caveats
-------
flat / e2e never materialised their split to disk. The "flat / e2e" half
of this comparison is regenerated *now* against the current Data/, which
is only meaningful if Data/ has not been touched since flat / e2e training.
If the server's Data/ has been modified after the flat / e2e checkpoints
were saved, run this script on a snapshot that matches training time.

Usage
-----
  python -m scripts.check_split_leakage \
      --stagewise-splits-dir pipeline/stagewise/splits \
      --data-root Data \
      --metadata-dir Data/metadata_code \
      --output results/split_leakage_report.txt
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple

import pandas as pd

# Make `pipeline` importable when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import random  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.data_utils import (  # noqa: E402
    _collect_samples,
    _split_indices_spatial,
    extract_cell_id,
)


SplitName = str  # "train" | "val" | "test"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _cell_id_or_path(path: Path) -> str:
    """Stable per-cell key. Prefers numeric cell_id from filename, falls back
    to the absolute path string when the filename does not match the
    `cell_(\\d+)_` pattern (older folders).
    """
    cid = extract_cell_id(path)
    return f"cell_{cid}" if cid is not None else str(path.resolve())


def _load_stagewise_splits(splits_dir: Path) -> Dict[SplitName, pd.DataFrame]:
    """Load the stagewise CSVs and add a `cell_key` column."""
    out: Dict[SplitName, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        csv_path = splits_dir / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected {csv_path}, not found.")
        df = pd.read_csv(csv_path)
        df["cell_key"] = df["filepath"].map(lambda p: _cell_id_or_path(Path(p)))
        out[split] = df
    return out


def _build_flat_e2e_splits(
    data_root: Path,
    metadata_dir: Path,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    tile_size: int,
) -> Dict[SplitName, pd.DataFrame]:
    """Recreate the split that `build_loaders` would have produced for flat/e2e.

    We replicate the two side-effects of `build_loaders` exactly:
      - `random.seed(seed); samples = random.sample(samples, len(samples))`
        (a shuffle that doesn't change tile assignment but matches behaviour)
      - then `_split_indices_spatial(...)` with the requested params.
    """
    samples = _collect_samples(data_root, include_hybrid=False)
    if not samples:
        raise RuntimeError(f"No samples found under {data_root}")
    random.seed(seed)
    samples = random.sample(samples, len(samples))

    train_idx, val_idx, test_idx, _ = _split_indices_spatial(
        samples,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        seed=seed,
        metadata_dir=metadata_dir,
        tile_size=tile_size,
    )

    inv_lin = {idx: name for name, idx in
               {n: i for i, n in enumerate(cfg.LINEAGES)}.items()}

    def _frame(indices: Iterable[int]) -> pd.DataFrame:
        rows = []
        for i in indices:
            path, lin_idx, sub_local_idx = samples[i]
            lineage = inv_lin[lin_idx]
            subtype = cfg.SUBTYPE_MAP[lineage][sub_local_idx]
            rows.append({
                "filepath": str(path),
                "class_name": subtype,
                "lineage": lineage,
                "cell_key": _cell_id_or_path(path),
            })
        return pd.DataFrame(rows)

    return {
        "train": _frame(train_idx),
        "val":   _frame(val_idx),
        "test":  _frame(test_idx),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _index_keys(splits: Dict[SplitName, pd.DataFrame]) -> Dict[SplitName, Set[str]]:
    return {split: set(df["cell_key"]) for split, df in splits.items()}


def _build_label_lookup(splits: Dict[SplitName, pd.DataFrame]) -> Dict[str, Tuple[SplitName, str]]:
    out: Dict[str, Tuple[SplitName, str]] = {}
    for split, df in splits.items():
        for key, label in zip(df["cell_key"], df["class_name"]):
            out[key] = (split, label)
    return out


def _format_overlap(name_a: str, name_b: str,
                     keys_a: Set[str], keys_b: Set[str]) -> str:
    inter = keys_a & keys_b
    pct_a = 100.0 * len(inter) / max(len(keys_a), 1)
    pct_b = 100.0 * len(inter) / max(len(keys_b), 1)
    return (f"  {name_a}  vs  {name_b}: "
            f"{len(inter):>7,} cells "
            f"({pct_a:5.1f}% of {name_a}, {pct_b:5.1f}% of {name_b})")


def _label_disagreements(
    label_a: Dict[str, Tuple[SplitName, str]],
    label_b: Dict[str, Tuple[SplitName, str]],
) -> Counter:
    """For cells present in both pipelines' indexes, count (label_a, label_b)
    pairs that disagree. Useful for spotting relabelling between snapshots.
    """
    counts: Counter = Counter()
    common = set(label_a) & set(label_b)
    for key in common:
        la = label_a[key][1]
        lb = label_b[key][1]
        if la != lb:
            counts[(la, lb)] += 1
    return counts


def _summary(stagewise: Dict[SplitName, pd.DataFrame],
             flat_e2e: Dict[SplitName, pd.DataFrame]) -> str:
    sw_keys = _index_keys(stagewise)
    fe_keys = _index_keys(flat_e2e)

    sw_total = sum(len(s) for s in sw_keys.values())
    fe_total = sum(len(s) for s in fe_keys.values())

    lines = []
    push = lines.append
    push("=" * 72)
    push("Cross-pipeline split leakage report")
    push("=" * 72)
    push("")
    push("Sizes:")
    push(f"  stagewise: train={len(sw_keys['train']):>6,}  "
         f"val={len(sw_keys['val']):>6,}  "
         f"test={len(sw_keys['test']):>6,}  total={sw_total:,}")
    push(f"  flat/e2e:  train={len(fe_keys['train']):>6,}  "
         f"val={len(fe_keys['val']):>6,}  "
         f"test={len(fe_keys['test']):>6,}  total={fe_total:,}")
    push("")
    push(f"Stagewise total - flat/e2e total = {sw_total - fe_total:+,}")
    push(f"  (positive => Data/ was larger when stagewise was trained, "
         f"or vice-versa)")
    push("")

    push("=== Apples-to-apples test set ===")
    push("(How many test cells are *the same cell* on both sides?)")
    push(_format_overlap("stagewise.test", "flat_e2e.test",
                         sw_keys["test"], fe_keys["test"]))
    push("")

    push("=== LEAKAGE: stagewise checkpoint sees flat/e2e test cells? ===")
    push("(Non-zero numbers below mean evaluating stagewise on flat/e2e test "
         "would be unfair.)")
    push(_format_overlap("flat_e2e.test", "stagewise.train",
                         fe_keys["test"], sw_keys["train"]))
    push(_format_overlap("flat_e2e.test", "stagewise.val",
                         fe_keys["test"], sw_keys["val"]))
    push("")

    push("=== LEAKAGE: flat/e2e checkpoints see stagewise test cells? ===")
    push("(Non-zero numbers below mean evaluating flat/e2e on stagewise test "
         "would be unfair.)")
    push(_format_overlap("stagewise.test", "flat_e2e.train",
                         sw_keys["test"], fe_keys["train"]))
    push(_format_overlap("stagewise.test", "flat_e2e.val",
                         sw_keys["test"], fe_keys["val"]))
    push("")

    push("=== Per-split overlaps (sanity) ===")
    push(_format_overlap("stagewise.train", "flat_e2e.train",
                         sw_keys["train"], fe_keys["train"]))
    push(_format_overlap("stagewise.val",   "flat_e2e.val",
                         sw_keys["val"],   fe_keys["val"]))
    push("")

    # Cells assigned to different splits between pipelines (if Data/ was
    # identical and seed/tile_size matched, this should be 0).
    sw_label = _build_label_lookup(stagewise)
    fe_label = _build_label_lookup(flat_e2e)
    cross_split = Counter()
    common = set(sw_label) & set(fe_label)
    for key in common:
        sa = sw_label[key][0]
        sb = fe_label[key][0]
        if sa != sb:
            cross_split[(sa, sb)] += 1
    push("=== Cells assigned to *different* splits across pipelines ===")
    push(f"  total: {sum(cross_split.values()):,}")
    if cross_split:
        for (sa, sb), n in sorted(cross_split.items(),
                                   key=lambda kv: -kv[1]):
            push(f"    stagewise.{sa:<5} -> flat_e2e.{sb:<5}: {n:>6,}")
    push("")

    # Label drift (relabelled cells)
    relabel = _label_disagreements(sw_label, fe_label)
    push("=== Label disagreements (same cell, different class_name) ===")
    push(f"  total relabelled cells: {sum(relabel.values()):,}")
    if relabel:
        push("  top 15 (stagewise -> flat_e2e):")
        for (la, lb), n in sorted(relabel.items(),
                                   key=lambda kv: -kv[1])[:15]:
            push(f"    {la:<28} -> {lb:<28}: {n:>5,}")
    push("")

    # Practical interpretation
    leakage_a = (len(fe_keys["test"] & sw_keys["train"]) +
                 len(fe_keys["test"] & sw_keys["val"]))
    leakage_b = (len(sw_keys["test"] & fe_keys["train"]) +
                 len(sw_keys["test"] & fe_keys["val"]))
    push("=== Recommendation ===")
    if leakage_a == 0 and leakage_b == 0:
        push("  No leakage in either direction. You can cross-evaluate")
        push("  stagewise on flat/e2e test (and reverse) WITHOUT retraining.")
        push("  Use the apples-to-apples intersection as the headline test set.")
    elif leakage_a == 0:
        push("  flat/e2e test is clean wrt stagewise training.")
        push("  -> Evaluate stagewise on flat/e2e test (no retraining).")
        push("  -> The reverse direction (flat/e2e on stagewise test) has "
             f"{leakage_b:,} leaked cells; either filter them out or skip.")
    elif leakage_b == 0:
        push("  stagewise test is clean wrt flat/e2e training.")
        push("  -> Evaluate flat/e2e on stagewise test (no retraining).")
        push("  -> The reverse direction has "
             f"{leakage_a:,} leaked cells; filter them out or skip.")
    else:
        push("  Both directions show leakage. Cleanest path is to retrain")
        push("  one pipeline on a unified split (or filter overlapping cells")
        push("  before reporting cross-evaluation numbers).")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stagewise-splits-dir", type=str, required=True,
                   help="Directory with train.csv / val.csv / test.csv "
                        "from `pipeline/stagewise/split.py`.")
    p.add_argument("--data-root", type=str, default=None,
                   help="Path to Data/ (default: cfg.DATA_ROOT).")
    p.add_argument("--metadata-dir", type=str, default=None,
                   help="cbr.csv folder (default: <data_root>/metadata_code).")
    p.add_argument("--seed", type=int, default=42,
                   help="Spatial split seed used by build_loaders (default 42).")
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--output", type=str, default=None,
                   help="Optional path to write the report. Always echoed to stdout.")
    return p.parse_args()


def main():
    args = parse_args()

    data_root = Path(args.data_root) if args.data_root else cfg.DATA_ROOT
    metadata_dir = (Path(args.metadata_dir) if args.metadata_dir
                    else data_root / "metadata_code")

    print(f"Stagewise splits: {args.stagewise_splits_dir}", flush=True)
    print(f"Data root:        {data_root}", flush=True)
    print(f"Metadata dir:     {metadata_dir}", flush=True)
    print(f"Split params:     seed={args.seed}, tile_size={args.tile_size}, "
          f"train={args.train_fraction}, val={args.val_fraction}", flush=True)
    print()

    stagewise = _load_stagewise_splits(Path(args.stagewise_splits_dir))
    flat_e2e = _build_flat_e2e_splits(
        data_root=data_root,
        metadata_dir=metadata_dir,
        seed=args.seed,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        tile_size=args.tile_size,
    )

    report = _summary(stagewise, flat_e2e)
    print(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"\nReport saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
