# Gene Baseline — Xenium Gene Expression Classifier

Purpose: prove the **information-theoretic ceiling of H&E** by training a
classifier on the *same cells'* Xenium gene-count features and comparing
accuracy to the H&E ViT models. Expected gap is ≥ 20 pp, which becomes
the headline finding of the thesis.

## Status

- ☑ Download Xenium output bundle (Replicate 1) — done
- ☑ Confirm gene panel size and which lineage markers are present
      (panel size = **300**; see "Marker subset" below)
- ☐ Verify cell_feature_matrix.h5 + cells.csv.gz match the H&E we already
      have (cell_id should match)
- ☐ Implement [dataset.py](dataset.py)
- ☐ Implement [model.py](model.py)
- ☐ Implement [run_train.py](run_train.py)
- ☐ Train + evaluate three model variants (see Experiments below)
- ☐ Write findings into `results/CONFUSION_CLUSTERS_FINDINGS.md` §7

## Three planned experiments

| # | Model | Input | Expected accuracy | Thesis role |
|---|---|---|---|---|
| **A** | `MarkerSubsetMLP` | 12 IHC-like lineage markers (see below) | ~0.85 | **Headline**: a clinically routine IHC-equivalent panel beats H&E by ~25 pp → quantifies the H&E gap |
| B | `GeneMLP` | Full Xenium panel (300 genes) | ~0.95 | Sanity bound — labels were derived from these counts so this is the upper bound |
| C | `MultimodalFusion` | ViT-CLS (768-dim) + gene counts | ~ same as B | Shows H&E is **redundant** once gene counts are available |

## Marker subset (12 IHC-like genes, all present in the 300-gene panel)

| Gene    | Lineage / cell type           | Replaces                              |
|---------|-------------------------------|---------------------------------------|
| CD3E    | T cells                       | CD3D (not in panel; CD3E is the same receptor) |
| MS4A1   | B cells                       | —                                     |
| CD68    | Macrophages (pan)             | —                                     |
| CD163   | Macrophages (M2)              | —                                     |
| KRT5    | Basal / myoepithelial         | —                                     |
| KRT14   | Basal / myoepithelial         | —                                     |
| ACTA2   | Myoepithelial / smooth muscle | —                                     |
| PECAM1  | Endothelial                   | —                                     |
| KRT8    | Luminal epithelial            | —                                     |
| CDH1    | Epithelial (E-cadherin)       | —                                     |
| POSTN   | Cancer-associated fibroblast  | COL1A1 (not in panel; POSTN is the strongest CAF signal) |
| LUM     | Stromal / ECM proteoglycan    | (added — gives stromal a 2nd channel since fibroblast genes are sparse in this panel) |

Other stromal genes available in the panel for ablation: PDGFRA, PDGFRB, FN1.

## File layout

```
pipeline/gene_baseline/
├── __init__.py
├── README.md              ← this file (plan + status + notes)
├── download_xenium.py     ← selective stream download from 10x ZIP
├── dataset.py             ← (TBD) cell × gene loader; reuses cbr.csv split
├── model.py               ← (TBD) GeneMLP / MarkerSubsetMLP / MultimodalFusion
└── run_train.py           ← (TBD) CLI: --variant {full, marker, multimodal}
```

## Important caveat (write into thesis upfront)

> The 13-class cell-type labels in this dataset were derived from gene
> expression by Janesick et al. 2023 (clustering + marker-based
> annotation). Therefore a classifier trained on the *full* gene panel is
> trivially expected to recover the labels with very high accuracy — the
> meaningful baseline is the **12-gene marker subset**, which simulates
> the information available from a routine IHC panel.

## Data dependencies

- `Data/xenium_rep1/cells.csv.gz`
- `Data/xenium_rep1/cell_feature_matrix.h5`
- `Data/xenium_rep1/gene_panel.json`
- `Data/metadata_code/cbr.csv` (already present — for cell_id ↔ image patch
  mapping; needed to align gene counts with the H&E split)

## Open questions

- Which 10x dataset does our existing H&E (`GSM7780153_Post-Xenium_HE_Rep1.ome.tif`)
  correspond to exactly? Top candidates:
    - **"FFPE Human Breast using the Entire Sample Area"**, Replicate 1
      (uses "Replicate 1/2" terminology, matches GSM7780153_Rep1 naming)
    - "FFPE Human Breast with Pre-designed Panel" / "Custom Add-on Panel"
      (uses "Tissue sample 1/2" — different terminology but same biology)
- Whether cell IDs are stable across 10x's multiple Xenium runs on the
  same tissue (Pre-designed vs Custom Add-on share the underlying tissue
  but may have different cell segmentation outputs).
