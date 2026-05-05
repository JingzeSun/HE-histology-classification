"""Selective streaming download of a Xenium Output Bundle.

Usage:
    pip install remotezip h5py
    python -m pipeline.gene_baseline.download_xenium --url <ZIP_URL> --out <OUT_DIR>

Both --url and --out are required. No defaults, no hardcoded paths.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

NEEDED = ["cell_feature_matrix.h5", "cells.csv.gz", "gene_panel.json"]
OPTIONAL = [
    "cells.parquet",
    "cell_feature_matrix/barcodes.tsv.gz",
    "cell_feature_matrix/features.tsv.gz",
    "cell_feature_matrix/matrix.mtx.gz",
    "experiment.xenium",
]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="ZIP URL of the Xenium Output Bundle.")
    p.add_argument("--out", required=True, help="Output directory.")
    return p.parse_args()

def _flatten(extracted: Path, out_root: Path, basename: str):
    target = out_root / basename
    if extracted.resolve() == target.resolve() or not extracted.exists():
        return
    extracted.rename(target)
    p = extracted.parent
    while p != out_root and p.exists():
        try: p.rmdir()
        except OSError: break
        p = p.parent

def main():
    args = parse_args()
    try:
        from remotezip import RemoteZip
    except ImportError:
        print("Install remotezip first: pip install remotezip h5py", file=sys.stderr)
        sys.exit(1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Streaming from {args.url}")
    print(f"Saving to     {out.resolve()}")

    with RemoteZip(args.url) as rz:
        names = rz.namelist()
        print(f"ZIP has {len(names)} entries")
        def match(t): return [n for n in names if n.endswith(t)]
        for f in NEEDED:
            m = match(f)
            if not m: print(f"  MISSING: {f}"); continue
            rz.extract(m[0], path=str(out))
            _flatten(out / m[0], out, Path(f).name)
            print(f"  ok  {f}")
        for f in OPTIONAL:
            m = match(f)
            if m:
                rz.extract(m[0], path=str(out))
                print(f"  ok  {f}")
            else:
                print(f"  -   skipped {f}")

    print(f"\nFiles in {out}:")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out)}  ({p.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    main()
