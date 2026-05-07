"""Survey ALL sheets in Janesick xlsx — see if any has wider H&E pairing.

Compares each sheet's `Barcode` column (where present) against the H&E
folder cell_ids to find the maximum coverage we can reach without going
through a separate spatial registration.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.lib import config as cfg
from pipeline.lib.data_utils import _collect_samples


def main() -> None:
    metadata_dir = cfg.DATA_ROOT / "metadata_code"
    xlsx_path = metadata_dir / "41467_2023_43458_MOESM4_ESM.xlsx"

    samples = _collect_samples(cfg.DATA_ROOT, include_hybrid=False)
    re_id = re.compile(r"cell_(\d+)_")
    he_barcodes = {int(re_id.search(Path(p).name).group(1))
                   for p, _, _ in samples if re_id.search(Path(p).name)}
    print(f"H&E unique Barcodes (clean 13-cls): {len(he_barcodes):,}")
    print()

    xls = pd.ExcelFile(xlsx_path)
    print(f"Sheets in {xlsx_path.name}:")
    for s in xls.sheet_names:
        print(f"  - {s!r}")
    print()

    summary = []
    for s in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=s, nrows=2)
        except Exception as e:
            print(f"[{s}] could not read: {e}")
            continue
        cols = list(df.columns)
        has_barcode = any(c.strip().lower() in ("barcode", "cell_id", "cellid")
                          for c in df.columns if isinstance(c, str))
        gene_like_cols = [c for c in cols
                          if isinstance(c, str)
                          and c.isupper()
                          and 2 <= len(c) <= 12
                          and not any(ch in c for ch in (" ", "/", "&"))]
        print(f"[{s}] cols={len(cols)} barcode={'YES' if has_barcode else 'no '} "
              f"gene-like-cols~{len(gene_like_cols)} sample={cols[:6]}")
        if has_barcode:
            full = pd.read_excel(xls, sheet_name=s)
            bc_col = next(c for c in full.columns
                          if isinstance(c, str)
                          and c.strip().lower() in ("barcode", "cell_id", "cellid"))
            raw = full[bc_col].dropna()
            try:
                ints = pd.to_numeric(raw, errors="raise").astype(int)
                sheet_bc = set(ints.tolist())
                bc_kind = "int"
            except (ValueError, TypeError):
                sheet_bc = set()
                bc_kind = "DNA-string (skipped)"
            overlap = he_barcodes & sheet_bc
            summary.append((s, len(full), len(sheet_bc), len(overlap),
                            len(gene_like_cols), bc_kind))

    print()
    print("Sheets with Barcode/cell_id — H&E overlap:")
    print(f"  {'sheet':<28} {'rows':>8} {'unique':>8} {'HE-overlap':>12} {'pct-HE':>8} {'genes~':>7}  {'kind'}")
    for s, n, u, ol, g, kind in summary:
        print(f"  {s:<28} {n:>8,} {u:>8,} {ol:>12,} {100*ol/len(he_barcodes):>7.1f}% {g:>7}  {kind}")


if __name__ == "__main__":
    main()
