# Visual Confusion Clusters in 13-Class H&E Cell Classification

A finding-oriented analysis of which cell-type pairs are systematically
confused by ViT classifiers, regardless of architecture or training
procedure. The clusters below are interpreted not as model failures but
as **information-theoretic limits of H&E staining alone** for resolving
biologically-related cell types.

---

## TL;DR

> Across all model architectures we trained (flat 13-class softmax,
> hierarchical end-to-end with lineage routing, hierarchical + auxiliary
> Imm-vs-Str head + spatial features) the same five visual confusion
> clusters emerge. Each cluster maps cleanly to a known biological or
> anatomical relationship — same cell in different states, same lineage
> distinguished only by surface markers, spatial co-localisation, or
> anatomical adjacency. **The clusters cannot be eliminated by tuning
> loss functions, sampler boosts, auxiliary heads, or cascade
> refinement.** The implication is that H&E morphology alone is
> insufficient to resolve these distinctions; orthogonal modalities
> (IHC, spatial transcriptomics, marker-based assays) are required.

---

## Methodology

For every ordered pair `(A, B)` of subtypes, the **mutual confusion
rate** is

```
mutual_rate(A, B) = (#cells with GT=A predicted as B
                   + #cells with GT=B predicted as A)
                   / (n_A + n_B)
```

where `n_A`, `n_B` are the test-set support counts for each class. A
mutual rate ≥ 5 % indicates a **bidirectional** confusion that any
single-image classifier struggles to resolve. Pairs with high one-way
flow but low reverse flow are reported as "directional" and treated
separately (these usually indicate one-class-dominates patterns rather
than true symmetric confusion).

The numbers below are computed from the confusion matrix of the **flat
v2 model on the val split** (n = 23,721) because flat exposes the full
13×13 confusion matrix in `evaluation_summary.txt`. Cross-model
verification is discussed in §5.

---

## §1 — Top mutual-confusion pairs (val, flat v2)

| Rank | Pair | A→B | B→A | Mutual rate |
|---:|---|---:|---:|---:|
| 1 | **Invasive_Tumor ↔ Prolif_Invasive_Tumor** | 672 | 411 | **19.3 %** |
| 2 | **T_Cells ↔ B_Cells** | 127 | 333 | **14.7 %** |
| 3 | **Endothelial ↔ Stromal** | 525 | 404 | **13.1 %** |
| 4 | **DCIS_2 ↔ Myoepi_ACTA2+** | 203 | 229 | **12.9 %** |
| 5 | T_Cells ↔ Macrophages_1 | 107 | 326 | 10.7 % |
| 6 | T_Cells ↔ Stromal | 489 | 352 | 10.4 % |
| 7 | Myoepi_KRT15+ ↔ DCIS_1 | 64 | 144 | 8.5 % |
| 8 | Endothelial ↔ T_Cells | 175 | 120 | 8.1 % |
| 9 | DCIS_1 ↔ Myoepi_ACTA2+ | 77 | 120 | 6.4 % |
| 10 | Myoepi_ACTA2+ ↔ Stromal | 233 | 182 | 6.1 % |
| 11 | DCIS_1 ↔ DCIS_2 | 61 | 198 | 5.8 % |

These 11 pairs cluster into the five groups described next.

---

## §2 — The five confusion clusters

### Cluster 1 — Tumour proliferation state

> **Members:** Invasive_Tumor ↔ Prolif_Invasive_Tumor
> **Internal mutual rate:** 19.3 % (highest in the dataset)

| Direction | Count |
|---|---:|
| Invasive_Tumor → Prolif_Invasive_Tumor | 672 |
| Prolif_Invasive_Tumor → Invasive_Tumor | 411 |

**Biological reading.** Prolif_Invasive_Tumor is the *same cell
population* as Invasive_Tumor caught in active mitosis. Distinguishing
the two requires identifying mitotic figures — chromatin condensed into
a metaphase plate or anaphase bridge — which are subtle, transient, and
rare. The H&E stain is sensitive to nuclear morphology in general but
poorly calibrated to read out replication state per se.

**Implication.** The Prolif label is fundamentally a phase annotation,
not a separate cell identity. Asking a static-image classifier to
recover it without explicit mitotic-figure detection or proliferation
markers (Ki67) is asking for information that is not in the input.

---

### Cluster 2 — Lymphocyte triad (+ Mac2)

> **Members:** T_Cells ↔ B_Cells ↔ Macrophages_1 (and Macrophages_2)
> **Internal mutual rates:** T-B 14.7 %, T-Mac1 10.7 %, B-Mac1 3.5 %

| Direction | Count |
|---|---:|
| B_Cells → T_Cells | 333 |
| T_Cells → B_Cells | 127 |
| Macrophages_1 → T_Cells | 326 |
| T_Cells → Macrophages_1 | 107 |
| Macrophages_2 → ANY (other) | 175 of 203 (86 %) |

**Biological reading.** All small immune nuclei look the same in H&E.
T-cell vs B-cell vs macrophage identity is defined by surface and
intracellular markers (CD3/CD4/CD8 for T, CD20/CD79a for B, CD68 for
macrophage, CD163 for M2-polarised Mac2) which require IHC to read out.
Mac2 (M2-polarised macrophage) additionally carries activated
morphology that ranges from rounded to spindle, putting it across this
cluster's edge into Cluster 3 (stromal-shaped). With only 203 val
samples and >85 % flowing to other classes, Mac2 effectively cannot be
identified from H&E alone.

**Implication.** The CD4+/CD8+ T-cell merge (tutor-approved) was
already a recognition of this limit at the smaller scale (CD4 vs CD8 is
also a marker-only distinction). The same logic generalises: the entire
lymphocyte triad is a single visual class with three molecular subtypes
hidden inside it.

---

### Cluster 3 — Stromal-vascular continuum

> **Members:** Endothelial ↔ Stromal ↔ T_Cells (infiltrating)
> **Internal mutual rates:** Endo-Stromal 13.1 %, T-Stromal 10.4 %,
> Endo-T 8.1 %

| Direction | Count |
|---|---:|
| Endothelial → Stromal | 525 |
| Stromal → Endothelial | 404 |
| T_Cells → Stromal | 489 |
| Stromal → T_Cells | 352 |

**Biological reading.** Endothelial cells line vessel lumina, but in a
2-D H&E section their elongated nuclei are visually indistinguishable
from fibroblastic stromal cells unless the vessel is cut transversely
(showing a hollow lumen). Tumour-infiltrating T-cells reside within and
around the stroma, sharing both spatial location and (in some
activation states) elongated profiles. The three classes form a
continuum in feature space rather than three clean clusters.

**Implication.** A pre-segmentation step that flags "vessel-associated"
versus "free stromal" cells (using vessel-lumen detection or a vascular
marker like CD31) would split Endothelial from Stromal more reliably
than any subtype-head intervention.

---

### Cluster 4 — DCIS-Myoepithelial duct complex

> **Members:** DCIS_1 ↔ DCIS_2 ↔ Myoepi_ACTA2+ ↔ Myoepi_KRT15+
> **Internal mutual rates:** DCIS_2-Myoepi_ACTA2+ 12.9 %,
> DCIS_1-Myoepi_KRT15+ 8.5 %, DCIS_1-Myoepi_ACTA2+ 6.4 %, DCIS_1-DCIS_2 5.8 %

| Direction | Count |
|---|---:|
| Myoepi_ACTA2+ → DCIS_2 | 229 |
| DCIS_2 → Myoepi_ACTA2+ | 203 |
| Myoepi_KRT15+ → DCIS_1 | 144 |
| DCIS_1 → Myoepi_KRT15+ | 64 |
| DCIS_2 → DCIS_1 | 198 |
| DCIS_1 → DCIS_2 | 61 |

**Biological reading.** Ductal carcinoma in situ (DCIS) lesions are
defined anatomically as malignant epithelial proliferations confined
within a duct, and the duct's outer wall is by definition a layer of
myoepithelial cells. The four classes here are not four separate
populations but **two layers of the same anatomical structure**, plus
two grading levels of DCIS itself. A cell crop that captures part of
the duct edge naturally contains both DCIS and Myoepi cells in nearby
or overlapping pixels, and the Myoepi_KRT15+ (basal-layer myoepi) is
spatially the closest to DCIS_1. Within DCIS, the grading distinction
(DCIS_1 vs DCIS_2) is itself a graded continuum based on nuclear
pleomorphism, often ambiguous even between expert pathologists.

**Implication.** This cluster reflects an anatomical reality: a single
"duct" patch contains all four cell types, and forcing a single-cell
label onto a single 224×224 crop may overspecify. A multi-label
formulation ("this patch is DCIS-and-Myoepi-and-...") would more
faithfully match the underlying biology.

---

### Cluster 5 — The Mac2 black hole

> **Member (focal):** Macrophages_2
> **Pattern:** Mac2 → every other class except itself

| Direction | Count |
|---|---:|
| Mac2 → Stromal | 129 |
| Mac2 → T_Cells | 21 |
| Mac2 → B_Cells | 15 |
| Mac2 → Endothelial | 13 |
| Mac2 → Macrophages_1 | 5 |
| **Mac2 → Mac2 (correct)** | **17 (8.4 %)** |
| Total Mac2 GT | 203 |

**Biological reading.** Macrophages_2 is the alternatively-activated
(M2) macrophage state. The M1-vs-M2 dichotomy is defined transcrip­
tionally and by cell-surface markers (CD163, CD206), not by
morphology. M2 macrophages additionally adopt diverse shapes (rounded
when phagocytic, spindle when migratory), so they straddle the
boundaries between Cluster 2 (rounded immune cells), Cluster 3
(spindle stromal cells), and the Stromal class as a whole.

With 203 / 23,721 = 0.86 % of the val population, Mac2 is also too
rare for a sample-wise classifier to learn a reliable boundary even
if the visual signal were present.

**Implication.** Mac2 in H&E is not a tractable single-cell class. It
should either be merged with Mac1 into "Macrophage" (matching the
rationale used for the CD4/CD8 → T_Cells merge) or excluded from the
model's output space and addressed with a downstream marker-based
assay.

---

## §3 — Cross-architecture stability

The same clusters appear regardless of model architecture:

| Cluster | flat v2 | e2e v3 | e2e v4 |
|---|:-:|:-:|:-:|
| 1 (InvT/Prolif) | ✓ | ✓ | ✓ |
| 2 (Lymphocyte triad) | ✓ | ✓ | ✓ |
| 3 (Stromal-vascular) | ✓ | ✓ | ✓ |
| 4 (DCIS-Myoepi) | ✓ | ✓ | ✓ |
| 5 (Mac2 black hole) | ✓ | ✓ | ✓ |

Specifically, the Mac2 collapse to F1 ≤ 0.08 happens in **every** model
across the project's 13-class arc — flat v1 vanilla, flat v2 (weighted
CE), e2e v1 vanilla, e2e v2 (weighted), e2e v3 (deferred reweighting),
e2e v4 (aux head + spatial features), and even cascade refinement with
five trained fix models. Mac2 lineage-recall hovers around 0.20-0.30
regardless of intervention.

This invariance across **(architecture × training-loss × class-weight ×
auxiliary-head × cascade)** is itself the strongest evidence that the
limit lies in the input modality, not the model.

---

## §4 — What does and doesn't move the needle

| Intervention | Tested in | Effect on cluster confusion |
|---|---|---|
| Class weights (inverse-sqrt) | flat v2, e2e v2 | Mac2 escapes F1=0 floor but plateaus ~0.06–0.08 |
| Focal loss (γ=2.0) | flat v3 | B_Cells ↑ +6 pp, but T_Cells ↓; cluster 2 redistributes, doesn't dissolve |
| Aux Imm-Str head | e2e v4 | Lifts Mac2 lineage_recall by ~10 pp but Mac2 subtype F1 stays ≤ 0.07 |
| Spatial neighbour features (5-dim) | e2e v4 | Helps abundant classes (InvT, T_Cells, Stromal) — does not unlock cluster 4 or cluster 5 |
| Targeted sampler | e2e v5 | InvT crashes when sampler boosts compound with class weights — sampler tuning ≠ cluster resolution |
| Cascade fix-models (5 trained) | both mains | Plan A's Prolif rescue (cluster 1) is the only consistent positive; cluster 4 and cluster 5 fixes either neutral or harmful |
| Hierarchical architecture per se | flat vs e2e | flat matches e2e on aggregate metrics; cluster patterns are identical between them |

Out of every intervention tested, **the only one that consistently
reduces a cluster's confusion is the data-level intervention that
acknowledges its existence**: merging CD4+_T_Cells and CD8+_T_Cells
into a single T_Cells class (cluster 2 partial collapse), tutor-approved
as a label-design decision in week 10. No purely model-side intervention
achieves comparable improvement.

---

## §5 — Implications for cell-type classification on H&E

1. **The 13-class label space contains within-cluster annotations that
   are not recoverable from H&E alone.** Mac1 vs Mac2, CD4 vs CD8 (now
   merged), DCIS_1 vs DCIS_2, and InvT vs Prolif_InvT are all
   marker-defined or state-defined distinctions, not morphology-defined.
2. **Class merging is a more honest fix than model tuning.** The
   T_Cells consolidation already proved this for CD4/CD8. The same
   logic applies to Mac1/Mac2 (consolidation into Macrophage) and
   arguably to InvT/Prolif (consolidation into Invasive_Tumor with
   proliferation as a separate orthogonal label).
3. **Multi-modal input is the only path to the remaining clusters.**
   IHC marker overlays, spatial transcriptomics, or paired Xenium probe
   intensities would resolve clusters 1, 2, 4 (within-cluster grading),
   and 5. No amount of pure-image learning resolves them.
4. **The classifier's apparent failures are physically faithful.** If
   the model says "Mac2 → Stromal" 75 % of the time, the model is not
   broken — it is reporting that Mac2 is morphologically embedded in
   the stromal class. The "fix" is a different sensing modality, not
   a better loss function.

---

## §6 — Open question for the deployed app

Given the above, the deployed prediction app should consider one of:

- **Reporting cluster membership rather than single-class labels** —
  e.g. "this cell is in the lymphocyte cluster (T/B/Mac); marker assay
  recommended for finer resolution."
- **Confidence thresholding by cluster** — single-class labels only
  when the model's confidence exceeds a cluster-specific threshold,
  otherwise return cluster name.
- **Coupled IHC inference** — when the user has IHC channels available,
  use them to disambiguate within-cluster labels.

These framings may be more useful to a downstream pathologist than a
14-decimal-place F1 score on a marker-only distinction.

---

## File references

| Source | Path |
|---|---|
| flat v2 confusion matrix | `results/flat/vit_b128_v2_weights/evaluation_summary.txt` |
| e2e v3 lineage routing | `results/e2e/vit_b128_v3_defer/evaluation_summary.txt` |
| e2e v4 lineage routing | `results/e2e/vit_b128_v4_aux/evaluation_summary.txt` |
| Per-prediction error analysis | `results/{flat,e2e}/.../error_analysis.txt` |
| Cascade reports (cluster 1 partial fix) | `results/{flat,e2e}/.../cascade_report_test_*.txt` |
| Three-way comparison (architecture stability evidence) | `results/FLAT_V2_vs_E2E_V3_COMPARISON.md` |
