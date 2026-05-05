# Gene-baseline Robustness Notes

Audit of the gene-baseline classifier (`pipeline/gene_baseline/`) along two
within-replicate robustness axes, plus the negative result for cross-replicate
evaluation. Numbers below are produced by the wrappers in this directory and
can be regenerated end-to-end in <15 minutes on a single GPU.

Date: 2026-05-06.

---

## TL;DR

| Metric                  | (a) Within-ROI spatial-tile (5 seeds) | (b) Cross-ROI leave-one-out (9 folds) | Δ (b − a) |
|-------------------------|---------------------------------------|---------------------------------------|----------:|
| **Lineage macro F1**    | **0.886 ± 0.007**                     | **0.853 ± 0.026**                     | −0.033    |
| Lineage balanced acc    | 0.890 ± 0.004                         | 0.867 ± 0.018                         | −0.023    |
| Lineage top-2 acc       | 0.991 ± 0.001                         | 0.990 ± 0.004                         | −0.001    |
| **Subtype macro F1**    | **0.578 ± 0.014**                     | **0.471 ± 0.064**                     | −0.107    |
| Hierarchical accuracy   | 0.761 ± 0.009                         | 0.605 ± 0.170                         | −0.156    |
| Lineage accuracy        | 0.928 ± 0.007                         | 0.898 ± 0.017                         | −0.030    |
| Subtype accuracy        | 0.770 ± 0.008                         | 0.623 ± 0.167                         | −0.147    |
| ECE                     | 0.114 ± 0.014                         | 0.082 ± 0.030                         | **−0.032 (improves)** |

Cross-replicate (rep1 → rep2) evaluation was attempted (Plan B) and failed — see
"Negative result" below.

---

## Thesis-ready paragraph

> We assess gene-baseline robustness on Replicate 1 along two axes.
>
> **(i) Within-ROI spatial-tile sensitivity.** Across 5 random spatial-split seeds, lineage macro F1 is **0.886 ± 0.007** and subtype macro F1 is **0.578 ± 0.014**, indicating the model is essentially insensitive to the random tile partition.
>
> **(ii) Cross-ROI generalisation (leave-one-out CV).** Holding each of the 9 Janesick ROIs (`InvasiveA`, `DCIS1A`–`DCIS1E`, `DCIS2A`–`DCIS2C`) out as test in turn, lineage macro F1 drops modestly to **0.853 ± 0.026** while subtype macro F1 drops to **0.471 ± 0.064** with standard deviation ≈ 5× larger. Top-2 lineage accuracy is unchanged (0.991 → 0.990), and ECE actually improves (0.114 → 0.082), indicating that the lineage-level signal is biology-fundamental rather than ROI-specific, while subtype distinctions are partially driven by local tumour-microenvironment composition.
>
> The most informative single fold is **`InvasiveA`-held-out**, which gives the highest per-fold lineage F1 (0.891) but the lowest per-fold subtype F1 (0.349). Because `InvasiveA` contains most of the slide's `Invasive_Tumor` cells, the remaining 8 training ROIs are DCIS-dominated and underexpose the model to in-distribution `Invasive_Tumor` examples; the held-out cells are therefore correctly placed at the *Tumour* lineage but cannot be resolved among `{Invasive_Tumor, Prolif_Invasive_Tumor, DCIS_1, DCIS_2}` subtypes. This is the canonical failure mode of cross-region CV when ROI composition is imbalanced, and it confirms that subtype-level performance partly reflects training access to the held-out region's dominant subtype, not generic marker-discrimination capacity.
>
> **Cross-replicate (rep1 → rep2) evaluation is not feasible on this dataset.** Janesick xlsx coordinates are in H&E pixel space (post-registration), while raw Xenium `cells.parquet` is in micron space, and the H&E ↔ Xenium registration parameters are not published in the supplementary. Both rigid and similarity-transform spatial registration via brute-force grid search yielded geometric alignments that scrambled biological signal (e.g., CD8A no longer enriched in T cells), so we restrict robustness claims to within-replicate evidence.

---

## (a) Within-ROI spatial-tile sensitivity (5 seeds)

Same training configuration; only the spatial-tile-split seed varies.
Standard deviations are uniformly small (max 0.014), confirming the
spatial-tile partition does not drive headline numbers.

| Metric                  | seed 0 | seed 1 | seed 42 | seed 100 | seed 2024 | mean ± std       |
|-------------------------|-------:|-------:|--------:|---------:|----------:|:-----------------|
| Lineage macro F1        | (see results/gene_baseline/marker_seeds/multiseed_summary.json) |||||  0.886 ± 0.007 |
| Subtype macro F1        |                                                                 |||||  0.578 ± 0.014 |

Reproduction:

```bash
python -m pipeline.gene_baseline.run_multiseed \
    --variant marker \
    --seeds 0 1 42 100 2024 \
    --epochs 30 --batch-size 256 --lr 1e-3 \
    --output-base saved_models/gene_baseline/marker_seeds \
    --results-base results/gene_baseline/marker_seeds
```

Outputs:
- `results/gene_baseline/marker_seeds/seed_*/evaluation_summary.txt`
- `results/gene_baseline/marker_seeds/multiseed_summary.json` (aggregate)

---

## (b) Cross-ROI leave-one-out CV (9 folds)

For each of the 9 Janesick ROIs in `Fig. 4b-d`, the named ROI is held out as
test; remaining 8 ROIs are spatial-tile-split into train (85%) / val (15%).

ROI sizes (cells passing the 13-clean-class filter):

| ROI       |  cells | dominant celltype mix                    |
|-----------|-------:|------------------------------------------|
| InvasiveA | 46,862 | Invasive_Tumor + Stromal + Macrophages  |
| DCIS2C    |  8,927 | DCIS_2 + Stromal                         |
| DCIS1A    |  8,530 | DCIS_1 + Invasive_Tumor + Stromal       |
| DCIS2A    |  7,762 | DCIS_2 + Stromal                         |
| DCIS2B    |  5,463 | DCIS_2 + Stromal                         |
| DCIS1D    |  4,768 | DCIS_1 + Stromal                         |
| DCIS1C    |  2,923 | DCIS_1 + Stromal                         |
| DCIS1B    |  1,357 | DCIS_1 + Stromal                         |
| DCIS1E    |  1,178 | DCIS_1 + Stromal                         |

The wide ROI size and composition spread is **why per-fold subtype F1 std is
≈0.06** while the lineage-level pooled signal stays stable: small DCIS
sub-regions are dominated by 1–2 celltypes, so the held-out test set has
several subtype classes nearly absent.

Reproduction:

```bash
python -m pipeline.gene_baseline.run_roi_holdout \
    --variant marker \
    --epochs 30 --batch-size 256 --lr 1e-3 \
    --output-base saved_models/gene_baseline/marker_roi \
    --results-base results/gene_baseline/marker_roi
```

Outputs:
- `results/gene_baseline/marker_roi/holdout_<ROI>/evaluation_summary.txt`
- `results/gene_baseline/marker_roi/roi_holdout_summary.json` (aggregate)

### Per-ROI difficulty

The 9 folds, sorted hardest → easiest by **lineage** F1:

| Fold (test ROI) | Lineage F1 | Subtype F1 |
|-----------------|-----------:|-----------:|
| DCIS1A          | **0.8139** |     0.4174 |
| DCIS1B          | **0.8146** |     0.5471 |
| DCIS2B          |     0.8403 |     0.5060 |
| DCIS1C          |     0.8507 |     0.4711 |
| DCIS1D          |     0.8544 |     0.4412 |
| DCIS2A          |     0.8703 |     0.5291 |
| DCIS2C          |     0.8742 |     0.5252 |
| DCIS1E          |     0.8798 |     0.4519 |
| InvasiveA       |     0.8908 | **0.3492** |

The **InvasiveA fold** is the most informative outlier: it has the
**highest lineage F1 (0.891)** but the **lowest subtype F1 (0.349)**.
The reason is structural — when `InvasiveA` is the test ROI, the training
pool (8 DCIS-flavoured ROIs) contains very few `Invasive_Tumor` cells, so
the model can still place the test cells in the *Tumour* lineage but
cannot resolve the within-Tumour subtypes (`Invasive_Tumor` vs
`Prolif_Invasive_Tumor` vs `DCIS_1` vs `DCIS_2`). This is precisely the
failure mode cross-ROI CV is meant to surface, and it confirms that
subtype-level performance partly reflects access to in-distribution
training examples of the held-out region's dominant subtype, not just
generic gene-marker discrimination ability.

Conversely, `DCIS1A` and `DCIS1B` give the lowest *lineage* F1 (≈0.81).
These are the most cell-type-mixed ROIs (DCIS_1 + Invasive_Tumor +
Stromal + Macrophages all present in non-trivial numbers), so the
held-out test set spans more lineages, exposing more lineage-confusion
opportunities than the more homogeneous DCIS-only sub-regions.

Re-generate the table with:

```bash
python -c "
import json
d = json.load(open('results/gene_baseline/marker_roi/roi_holdout_summary.json'))
rows = [(roi, m['lineage_macro_f1'], m['subtype_macro_f1'])
        for roi, m in d['per_roi'].items()]
rows.sort(key=lambda r: r[1])
for roi, lin, sub in rows:
    print(f'{roi:12s}  lineage F1={lin:.4f}  subtype F1={sub:.4f}')
"
```

---

## Negative result: cross-replicate (rep1 → rep2) is infeasible (Plan B)

We attempted to use Replicate 2 (`GSM7780154`, `Sup. Fig. 5 Xenium Rep 2` sheet,
118,752 cells with `Celltype` labels) as an external test set for the rep1-trained
model. Two coordinate systems are involved:

| Source                  | Coord origin / units              | Bbox (rep2)                              |
|-------------------------|-----------------------------------|------------------------------------------|
| `Sup. Fig. 5 Xenium Rep 2` (Janesick xlsx) | H&E pixel space (post-registration) | x ∈ [2.4, 7522.2], y ∈ [1.5, 5472.5]    |
| `Data/xenium_rep2/cells.parquet`           | raw Xenium microns                  | x ∈ [501.7, 10775.5], y ∈ [785.8, 23145.8] |

Direct nearest-neighbour matching gives median NN distance ≈ 744 µm
(~70 cell diameters) — clearly different coord spaces. Janesick et al.
do not publish the H&E ↔ Xenium registration parameters in the
supplementary.

We attempted spatial registration via:

1. **Phase correlation on 2D point-density histograms** — converged to a
   degenerate offset (`dy = −10,700`, 0/3,356 sample matches < 1 µm).
2. **Brute-force grid search over 8 rigid orientations × 4 scales × 20×20
   translation** — found the lowest-residual transform at
   `(orient=flip_y, scale=0.5, dx=3425, dy=15207)` with median NN ≈ 4.9 µm
   (geometrically tight). However the resulting cell-to-cell mapping is
   **biologically wrong**: marker enrichment fails (CD8A in CD8+_T_Cells =
   0.046 vs Prolif_Invasive_Tumor = 0.053; MZB1 in B_Cells = 0.004 vs
   T_Cell_&_Tumor_Hybrid = 0.033), 1–2 orders of magnitude weaker than the
   clean rep1 enrichment (CD8A → CD8+_T_Cells = 1.333). The transform aligns
   Janesick's curated point cloud onto a high-density region of `cells.parquet`
   by chance, not onto the same physical cells.

Without a non-rigid registration (which would require ground-truth
correspondences) or access to the raw H&E ↔ Xenium transformation matrix,
cross-replicate gene-baseline evaluation cannot be performed honestly on
this dataset. The robustness story is therefore restricted to the
within-replicate evidence above.

A previous version of `XENIUM_PAIRING_FINDINGS.md` claimed "perfect
pairing" between H&E and Xenium cells via shared `cell_id`. That claim was
overturned during this audit — the H&E folder cell_ids use Janesick's Barcode
space (1..167,780 from `Fig. 3e-j Xenium`), not the Xenium .h5 cell_id space
(1..892,966 from `cells.csv.gz`). See the correction notice at the top of
that file.
