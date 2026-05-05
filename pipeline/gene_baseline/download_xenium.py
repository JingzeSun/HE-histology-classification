"""Selective streaming download of the Xenium Output Bundle.

A full Xenium output bundle is ~50 GB but we only need:
  * cell_feature_matrix.h5  (the cell × gene HDF5 matrix, ~100 MB)
  * cells.csv.gz            (per-cell summary: cell_id + (x, y) + counts)
  * gene_panel.json         (gene name list)

Total selective download: ~150-300 MB instead of 50 GB.

Uses remotezip (which exploits HTTP range requests on the 10x S3 bucket)
to fetch only the bytes we need.

Usage:
    pip install remotezip h5py
    # 1. Edit ZIP_URL below to the "Xenium Output Bundle (full)" URL from
    #    the 10x Genomics dataset page — right-click "Copy link address"
    # 2. Run:
    python pipeline/gene_baseline/download_xenium.py

Outputs land in Data/xenium_rep1/.
"""
from pathlib import Path
import sys

# ============================================================
# EDIT THIS — the .zip URL for the Xenium Output Bundle (full)
# Get it by right-clicking the "Xenium Output Bundle (full)" link
# on the dataset page and choosing "Copy link address".
# ============================================================
ZIP_URL = "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/1.0.2/Xenium_V1_FFPE_Human_Breast_IDC_Big_1/Xenium_V1_FFPE_Human_Breast_IDC_Big_1_outs.zip"

# Where to save the extracted small files.
OUT = Path("Data/xenium_rep1")

# Files we MUST extract.
NEEDED = [
    "cell_feature_matrix.h5",
    "cells.csv.gz",
    "gene_panel.json",
]

# Files that are nice to have (MEX format alternative + parquet).
# If they're not in the ZIP, we silently skip them.
OPTIONAL = [
    "cell_feature_matrix/barcodes.tsv.gz",
    "cell_feature_matrix/features.tsv.gz",
    "cell_feature_matrix/matrix.mtx.gz",
    "cells.parquet",
    "experiment.xenium",
]


def main():
    try:
        from remotezip import RemoteZip
    except ImportError:
        print("Install remotezip first: pip install remotezip h5py", file=sys.stderr)
        sys.exit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Streaming from {ZIP_URL}")
    print(f"Saving to {OUT.resolve()}")
    print()

    with RemoteZip(ZIP_URL) as rz:
        all_names = rz.namelist()
        print(f"ZIP contains {len(all_names)} entries")

        def fuzzy_match(target: str):
            return [n for n in all_names if n.endswith(target)]

        # NEEDED files
        for f in NEEDED:
            matches = fuzzy_match(f)
            if not matches:
                print(f"  ✗ MISSING: {f}")
                continue
            path_in_zip = matches[0]
            print(f"  ✓ {f} (zip path: {path_in_zip})")
            rz.extract(path_in_zip, path=str(OUT))
            # Flatten: move from sub-path to OUT root if needed
            extracted = OUT / path_in_zip
            target = OUT / Path(f).name
            if extracted.resolve() != target.resolve() and extracted.exists():
                extracted.rename(target)
                # try to clean up any empty parent directories
                parent = extracted.parent
                while parent != OUT and parent.exists():
                    try:
                        parent.rmdir()
                        parent = parent.parent
                    except OSError:
                        break

        print()
        print("Optional files:")
        for f in OPTIONAL:
            matches = fuzzy_match(f)
            if not matches:
                print(f"  - skipped {f} (not present)")
                continue
            rz.extract(matches[0], path=str(OUT))
            print(f"  ✓ {f}")

    print(f"\nDone. Files in {OUT}:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  {p.relative_to(OUT)}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
