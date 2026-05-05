# Flat v2 vs E2E v3 — Head-to-Head Comparison

Direct comparison of the two deployment-candidate models from the 13-class
arc, both evaluated on the **same** spatial val split (n = 23,721) under
the merged-T_Cells label schema.

| Configuration | flat v2 | e2e v3 |
|---|---|---|
| Architecture | Single 13-class softmax | Lineage head + 3 subtype heads |
| Class weights | inverse-sqrt | per-class (Prolif=5.0, Mac2=5.5, Periv=2.5) |
| Lineage weight | n/a | immune-weight 1.3 |
| Label smoothing | 0.1 | n/a |
| Deferred reweight | n/a | start=5, ramp=3 epochs |
| Spatial features | none | none (added in v4) |
| Aux head | none | none (added in v4) |

---

## Aggregate Metrics

| Metric | flat v2 | e2e v3 | Δ | Winner |
|---|---:|---:|---:|---|
| Accuracy / hier_acc | 0.5317 | **0.5424** | -1.07 pp | e2e |
| **Subtype macro F1** | **0.3497** | 0.3299 | **+1.98 pp** | **flat** |
| Lineage macro F1 (derived) | 0.6946 | **0.7151** | -2.05 pp | e2e |
| Lineage accuracy | 0.7271 | **0.7369** | -0.98 pp | e2e |
| Subtype balanced accuracy | 0.3570 | — | — | — |
| Top-2 lineage accuracy | — | 0.9414 | — | — |
| ECE | **0.0409** | (not reported) | — | flat well-calibrated |

**Top-line trade-off**:
- E2E wins by ~1–2 pp on aggregate metrics that measure overall correctness
  (accuracy, lineage routing).
- Flat wins by ~2 pp on subtype macro F1, the metric that measures
  per-class balance.

---

## Per-Class F1 (head-to-head, all 13 classes)

| Class | Support | flat v2 | e2e v3 | Δ | Winner |
|---|---:|---:|---:|---:|---|
| Invasive_Tumor | 5029 | 0.7045 | **0.7180** | -1.35 pp | e2e |
| Prolif_Invasive_Tumor | 596 | **0.1543** | 0.1410 | +1.33 pp | flat |
| DCIS_1 | 2087 | **0.6833** | 0.6288 | **+5.45 pp** | **flat** |
| DCIS_2 | 2346 | **0.6865** | 0.6703 | +1.62 pp | flat |
| T_Cells | 2309 | 0.4908 | **0.5264** | -3.56 pp | e2e |
| B_Cells | 830 | **0.1188** | 0.0712 | **+4.76 pp** | **flat** |
| Macrophages_1 | 1736 | 0.0875 | **0.1319** | -4.44 pp | e2e |
| **Macrophages_2** | 203 | **0.0690** | 0.0447 | **+2.43 pp** | **flat** |
| Endothelial | 1332 | **0.2074** | 0.1007 | **+10.67 pp** | **flat** |
| Myoepi_ACTA2+ | 1006 | **0.2946** | 0.2669 | +2.77 pp | flat |
| Myoepi_KRT15+ | 359 | **0.3631** | 0.2414 | **+12.17 pp** | **flat** |
| Perivascular-Like | 105 | 0.0714 | **0.1350** | -6.36 pp | e2e |
| Stromal | 5783 | 0.6149 | 0.6130 | +0.19 pp | tied |

**Class-level scoreboard: flat 8, e2e 4, tied 1.**

---

## Lineage Routing (from confusion matrices)

How often does each true subtype reach its correct lineage?

| GT subtype → correct lineage | flat v2 | e2e v3 | Δ |
|---|---:|---:|---:|
| T_Cells → Immune | 0.628 | **0.74** | -11 pp |
| B_Cells → Immune | 0.555 | **0.61** | -6 pp |
| Macrophages_1 → Immune | 0.309 | **0.41** | -10 pp |
| **Macrophages_2 → Immune** | **0.286** | 0.24 | **+5 pp** (flat reverses) |
| Myoepi_KRT15+ → Stromal | **0.532** | 0.42 | +11 pp |
| Endothelial → Stromal | 0.665 | 0.625 | +4 pp |
| Invasive_Tumor → Tumour | 0.894 | ~0.92 | ≈ |

E2E's `--immune-weight 1.3` lifts T_Cells / B_Cells / Mac1 routing by 6–11
pp, but **Macrophages_2 routing is actually higher in flat** — likely
because Mac2 inside e2e's Immune subtype head is crowded out by T_Cells
(largest class in the head); flat sidesteps that bottleneck entirely.

---

## Where Flat Wins (8 Classes)

Sorted by margin:

1. **Myoepi_KRT15+** +12.17 pp
2. **Endothelial** +10.67 pp
3. **DCIS_1** +5.45 pp
4. **B_Cells** +4.76 pp
5. **Myoepi_ACTA2+** +2.77 pp
6. **Macrophages_2** +2.43 pp
7. **DCIS_2** +1.62 pp
8. **Prolif_Invasive_Tumor** +1.33 pp

**Why flat wins these classes**

These are precisely the subtypes that get squeezed inside e2e's lineage
routing:

- **Myoepi (both ACTA2+ and KRT15+)** straddles the Tumour/Stromal
  boundary; the lineage head routes ~40–55 % to the wrong lineage,
  guaranteeing failure regardless of what the subtype heads do.
- **Endothelial** is borderline Immune/Stromal — `immune-weight 1.3`
  pulls 23 % of Endothelial cells into the Immune lineage in e2e v3.
- **DCIS_1 / DCIS_2** compete with InvT (the dominant Tumour class) inside
  the Tumour subtype head. Class weights help less because all four are
  Tumour subtypes — there is no lineage-level pressure to differentiate.
- **B_Cells / Mac2** are the small Immune classes; they get crowded by
  T_Cells (largest) inside the Immune subtype head.

In all eight cases, the flat 13-class softmax allows direct competition
on equal gradient footing, while inverse-sqrt class weights provide
adequate per-class gradient amplification without inducing the cross-
lineage misrouting that hurts e2e.

---

## Where E2E Wins (4 Classes)

Sorted by margin:

1. **Perivascular-Like** +6.36 pp
2. **Macrophages_1** +4.44 pp
3. **T_Cells** +3.56 pp
4. **Invasive_Tumor** +1.35 pp

**Why e2e wins these classes**

These classes benefit from hierarchical lineage prior:

- **Periv** has only n = 105 in val and competes against Stromal (n =
  5783) in flat — class weights help, but the Stromal subtype head in
  e2e v3 (after deferred reweighting stabilises features) builds a
  cleaner Periv decision boundary.
- **T_Cells / Macrophages_1** are the dominant Immune subtypes; they
  benefit directly from `--immune-weight 1.3` boosting their lineage
  routing (T_Cells routing +11 pp, Mac1 +10 pp vs flat).
- **Invasive_Tumor** is the dominant Tumour subtype; the Tumour subtype
  head sees a cleaner gradient signal once the lineage head correctly
  routes ~92 % of Tumour samples.

The pattern is consistent: e2e wins when the class is **medium-to-
abundant within its lineage** and **lineage-routing helps lock it in**.

---

## Calibration

flat v2 ECE: **0.0409** (well-calibrated for a 13-class deep model).

e2e v3 evaluation summary does not include ECE directly, but earlier
analysis of e2e v3 reliability diagrams showed comparable calibration
(both well below the ~0.10 threshold seen in v4 / v5 with focal /
sampler interventions).

---

## Thesis-Level Conclusion

> **The flat-versus-hierarchical decision is not binary; it is a class-
> by-class trade-off.** Under the 13-class label schema (with CD4+ and
> CD8+ T cells consolidated into T_Cells), a flat ViT classifier with
> inverse-sqrt class weights and label smoothing matches the
> hierarchical end-to-end architecture on aggregate metrics (accuracy
> within 1.1 pp, lineage macro F1 within 2.1 pp), and **outperforms it
> on subtype macro F1 by 2.0 pp**. The class-level breakdown shows that
> flat is stronger on **8 of 13 subtypes**, including **4 of the 5 hard
> minorities** (Prolif_Invasive_Tumor, B_Cells, Macrophages_2, Myoepi_
> KRT15+). The hierarchical model retains an advantage only on classes
> that benefit from explicit lineage routing — primarily the medium-to-
> abundant subtypes within their lineage (T_Cells, Macrophages_1,
> Invasive_Tumor) plus the very small Perivascular-Like class.
>
> The conclusion is that hierarchical architecture's value is **not in
> the lineage head per se**, but in the engineering levers it exposes
> (per-lineage weights, auxiliary heads, spatial features) that are
> activated only in later configurations (e2e v4 + the fix-model
> cascade). For loss-side-only interventions, a flat classifier is the
> stronger and simpler baseline.

---

## Recommended Deployment Combination (for the report)

| Role | Model | Justification |
|---|---|---|
| Primary deployment | **e2e v3 or v4** + fix-model cascade | Highest hier_acc + lineage routing; refined by fix sub-classifiers for low-precision predictions |
| Comparison baseline | **flat v2** | Strongest minority recovery from a single softmax + simple weighted CE; demonstrates hierarchy is not free |
| Ablation reference | flat v1 (vanilla CE), e2e v1 (vanilla hierarchical) | Establishes that 13-class T_Cells consolidation alone closes the e2e–flat gap to within 0.5 pp |

The narrative for the thesis: *we deploy the hierarchical model with a
cascade of fix sub-classifiers as the primary system, but the flat
baseline (with light loss-side correction) is reported alongside as
evidence that hierarchical architecture is not unconditionally superior
on this dataset.*

---

## File References

| Source | Path |
|---|---|
| flat v2 metrics | `results/flat/vit_b128_v2_weights/evaluation_summary.txt` |
| e2e v3 metrics | `results/e2e/vit_b128_v3_defer/evaluation_summary.txt` |
| flat experiment plan | `results/flat/FLAT_PLAN_13CLS.md` |
| e2e experiment plan | `results/e2e/E2E_PLAN_13CLS.md` |
| Per-prediction error analyses (drove the fix-model design) | `results/e2e/{vit_b128_v3_defer,vit_b128_v4_aux}/error_analysis.txt` |
