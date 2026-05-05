# Xenium ↔ H&E Pairing Findings

Memo capturing the data-alignment audit done on 2026-05-05 to confirm that
the gene-baseline experiment is rigorously comparable to the H&E models
(flat / e2e / stagewise) on this dataset.

## ⚠️ 2026-05-06 correction

The TL;DR below ("pairing is perfect") was **wrong** — the H&E
folder cell_ids on disk use Janesick's *Barcode* space (1..167,780,
from `Fig. 3e-j Xenium` of the Janesick supplementary xlsx), NOT the
Xenium `.h5` / `cells.csv.gz` cell_id space (1..892,966). The two
ID spaces are unrelated, and direct spatial registration of the two
coordinate systems was inconclusive (FFT phase correlation collapsed,
transcript-count anchoring found only 15 candidates).

**Verification:** marker-enrichment audit on the original join showed
*zero* signal — CD3E mean log1p was 0.030 in CD8+_T_Cells vs 0.037 in
Invasive_Tumor; ACTA2 was not the top class for `Myoepi_ACTA2+` (which
is literally named after high ACTA2). After re-mapping via fig3↔cells
spatial NN, the signal was still absent.

**Resolution (Plan B):** the gene-baseline pipeline now reads gene
counts and labels directly from the **`Fig. 4b-d`** sheet of the
Janesick xlsx, where 87,770 cells × 33 genes × `celltype` are
pre-aligned in a single table. Marker enrichment is now clean
(MZB1→B_Cells=1.31, PECAM1→Endothelial=1.70, KRT15→Myoepi_KRT15+=2.05,
POSTN→Stromal=2.47, etc.). Trade-offs: 33 genes instead of 300, ~84.5k
cells (after applying EXCLUDED_FOLDERS / canonical T_Cells merge), and
a comparable-but-not-byte-identical spatial split vs flat/e2e/stagewise.

See `pipeline/gene_baseline/dataset.py` for the implementation.

The original (now-incorrect) memo is preserved below for reference.

---

## TL;DR (incorrect — see correction above)

Pairing is **perfect**: every H&E cell has a matching Xenium gene vector,
because the H&E and Xenium were imaged on the **same physical slice**
(10x's "Post-Xenium H&E" workflow — Xenium first, then H&E stain on top).

| Source | Count | cell_id range |
|---|---:|---|
| H&E images on disk (after EXCLUDED_FOLDERS filter, 13 clean classes only) | 164,105 PNGs (164,005 unique cell_ids) | 1 – 167,780 |
| Xenium `cells.csv.gz` (whole-tissue) | 892,966 cells | 1 – 892,966 |
| **Intersection** | **164,005 cells (100.00 %)** | full coverage |

The 100 PNG files that are not unique cell_ids represent ~100 cells
appearing in two folders — most likely the hybrid classes
(`Stromal_and_T_Cell_Hybrid`, `T_Cell_and_Tumor_Hybrid`) being duplicated
into their constituent classes. Both hybrid folders are already in
`config.HYBRID_SUBTYPES` and excluded by `pipeline.stagewise.split` and
the flat / e2e baselines, so this duplication is downstream of our split
and only matters when **building the gene-baseline dataset**, where we
should `dedupe(cell_id)` and report the resulting paired count.

## Why this gives us a publication-grade comparison

Because the two modalities are **two views of the same physical cells**
(same slice, same segmentation, same cell_id space), gene-vs-H&E
performance is a clean controlled comparison:

- Same 164,005 cells
- Same spatial split (using `cbr.csv` tile coordinates, `seed=42`)
- Same 13-class labels (after `FOLDER_TO_CANONICAL` + `EXCLUDED_FOLDERS`)
- Only variable: input modality (H&E pixels vs Xenium 300-gene vector or
  12-gene IHC-like subset)

This lets us write the headline claim as:

> On 164,005 paired cells (100 % cell_id-matched), the 12-gene IHC-like
> marker subset achieves X % accuracy vs the H&E ViT model's Y %,
> demonstrating that ...

## Data layout reference

```
Data/
├── <13 class folders>/cell_<id>_<size>.png    ← H&E patches (164,105 total)
├── metadata_code/
│   ├── cbr.csv                                ← 2,181,086 rows = boundary
│   │                                            VERTICES (multiple per cell);
│   │                                            cell-level coords come from
│   │                                            cells.csv.gz, NOT from cbr
│   ├── cell_boundaries.csv                    ← (alternate boundary repr)
│   ├── GSM7780153_Post-Xenium_HE_Rep1.ome.tif
│   └── 41467_2023_43458_MOESM4_ESM.xlsx       ← Janesick 2023 supplementary
└── xenium_rep1/
    ├── cells.csv.gz                           ← 892,966 cells: cell_id,
    │                                             x_centroid, y_centroid,
    │                                             total_counts, cell_area, ...
    ├── cell_feature_matrix.h5                 ← sparse counts matrix
    ├── cell_feature_matrix/                   ← (10x-style flat repr)
    ├── cells.parquet                          ← (alternate cells repr)
    └── gene_panel.json                        ← 300 genes, see "Marker subset"
```

## Marker subset (verified against the 300-gene panel)

12 IHC-like genes, **all present in the panel**:

```
CD3E   MS4A1   CD68   CD163       (immune)
KRT5   KRT14   ACTA2  PECAM1      (basal / vascular)
KRT8   CDH1    POSTN  LUM         (luminal / stromal)
```

Substitutions vs the textbook list:

- `CD3D → CD3E`: CD3D not in panel; CD3E is the same receptor subunit and
  marks all T cells equivalently.
- `COL1A1 → POSTN`: no collagen genes in the 300-gene panel; POSTN
  (periostin) is the strongest cancer-associated-fibroblast marker
  among the available stromal genes (PDGFRA, PDGFRB, LUM, POSTN, FN1).
- `LUM` added: gives the stromal lineage a 2nd signal channel since
  fibroblast genes are sparse in this panel.

Other stromal genes available in the panel for ablation: PDGFRA, PDGFRB,
FN1.

## Implementation requirements for `pipeline.gene_baseline.dataset`

When the dataset is implemented, these checks must be honoured to
preserve comparability:

1. **Cell index build**: scan `Data/<class>/*.png`, regex out cell_id,
   dedupe (drop the ~100 hybrid duplicates), join to canonical 13-class
   label via `FOLDER_TO_CANONICAL`. Skip anything in `EXCLUDED_FOLDERS`
   or `HYBRID_SUBTYPES`.
2. **Xenium join**: index `cell_feature_matrix.h5` by row order; the row
   order matches `cells.csv.gz`'s cell_id ascending order (verify on
   first run). Pull the sparse gene vector for each paired cell_id.
3. **Spatial split**: pass the cell list to
   `pipeline.lib.data_utils._split_indices_spatial(seed=42, tile_size=1024)`
   — produces train/val/test indices that are cell-by-cell identical to
   what flat / e2e / stagewise see.
4. **Sanity dump**: write `paired_cells_summary.txt` with:
   ```
   H&E unique cells (clean classes):     164,005
   Xenium total cells:                   892,966
   Paired (in both):                     164,005 (100.00 %)
   After spatial split — train / val / test : ... / ... / ...
   Hybrid duplicates dropped:            ~100
   ```
   This number goes straight into the thesis to forestall the "are these
   really the same cells?" reviewer question.

## Caveats to disclose in the thesis

1. **Labels were derived from gene expression** (Janesick et al. 2023
   used clustering + marker annotation on the Xenium counts to define
   the 13 classes). Therefore training a classifier on the **full**
   300-gene panel and predicting label is partially circular — accuracy
   will be ~0.95+ trivially. **Headline must be the 12-gene marker
   subset**, which simulates routine clinical IHC and is the meaningful
   counterfactual to "what could H&E theoretically reach".

2. **Spatial autocorrelation** (cells in the same tile have correlated
   gene expression) is handled by the spatial split — train and test
   tiles do not overlap. This is the same protection flat / e2e /
   stagewise already use.

## Source of truth for these numbers

This audit was done by counting filenames and matching against
`cells.csv.gz`. Re-run in seconds via:

```python
import re, pandas as pd
from pathlib import Path

re_id = re.compile(r"cell_(\d+)_")
exclude = {"metadata_code", "xenium_rep1"}
cell_ids = set()
total_pngs = 0
for d in sorted(Path("Data").iterdir()):
    if not d.is_dir() or d.name in exclude:
        continue
    for p in d.iterdir():
        if p.suffix.lower() != ".png":
            continue
        total_pngs += 1
        m = re_id.search(p.name)
        if m:
            cell_ids.add(int(m.group(1)))

xen = pd.read_csv("Data/xenium_rep1/cells.csv.gz")
xen_ids = set(xen["cell_id"].astype(int).tolist())
print(f"H&E PNGs: {total_pngs}, unique cell_ids: {len(cell_ids)}")
print(f"Xenium cells: {len(xen_ids)}")
print(f"Paired: {len(cell_ids & xen_ids)} ({len(cell_ids & xen_ids)/len(cell_ids)*100:.2f} %)")
```

Note: the above includes hybrid / rare folders in `total_pngs` if you
don't pre-filter; see the audit numbers section above for the
post-filter (13 clean classes only) baseline.
