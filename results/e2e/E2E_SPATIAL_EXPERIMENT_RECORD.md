# E2E Spatial Experiment Record and Next-Step Plan

## Scope
This report compares the two latest spatial E2E runs:
- ViT + Linear head: results/e2e/vit_linear_spatial/evaluation_summary.txt
- ViT + MLP head: results/e2e/vit_mlp_spatial/evaluation_summary.txt

Reference workflow and ablation principles follow EXPERIMENT_PLAYBOOK.md.

---

## 1. Head Comparison (Spatial Only)

### Summary table

| Metric | ViT + Linear | ViT + MLP | Better |
|---|---:|---:|---|
| Lineage macro F1 | 0.6597 | 0.6588 | Linear (tiny) |
| Lineage balanced acc | 0.6689 | 0.6724 | MLP (tiny) |
| Lineage top-2 acc | 0.9202 | 0.9294 | MLP |
| Subtype macro F1 (14-class global) | 0.3105 | 0.3025 | Linear |
| Subtype accuracy | 0.5029 | 0.4825 | Linear |
| Hierarchical accuracy | 0.4469 | 0.4289 | Linear |

### Decision
For spatial runs, the Linear head is currently the stronger deployment candidate.
Reason: the target metrics (Subtype accuracy and Hierarchical accuracy) are clearly higher with Linear.

---

## 2. Class-Level Diagnosis (from ViT + Linear Spatial)

Current subtype order (global 14 classes):
1. Invasive_Tumor
2. Prolif_Invasive_Tumor
3. DCIS_1
4. DCIS_2
5. CD4+_T_Cells
6. CD8+_T_Cells
7. B_Cells
8. Macrophages_1
9. Macrophages_2
10. Endothelial
11. Myoepi_ACTA2+
12. Myoepi_KRT15+
13. Perivascular-Like
14. Stromal

### Most critical weak classes (F1)
- Perivascular-Like: F1 0.0447, recall 0.0265 (critical failure)
- Macrophages_2: F1 0.0757
- Macrophages_1: F1 0.1488
- Prolif_Invasive_Tumor: F1 0.1605
- B_Cells: F1 0.1662
- CD8+_T_Cells: F1 0.1784
- Endothelial: F1 0.2046

### Stronger classes
- DCIS_2: F1 0.6935
- Invasive_Tumor: F1 0.6297
- DCIS_1: F1 0.5679
- Stromal: F1 0.5720

Interpretation: the long-tail and immune/stromal minority subtypes are still the main bottleneck.

---

## 3. Weighting Strategy Recommendation

Use ViT + Linear as baseline and increase attention to weak immune/stromal classes.

### Recommended initial weights (v1)
- immune-weight: 1.30
- subtype-weight: 1.20

Per-subtype:
- weight-perivascular-like: 3.00
- weight-macrophages-2: 2.60
- weight-macrophages-1: 2.20
- weight-prolif-invasive-tumor: 2.00
- weight-b-cells: 2.00
- weight-cd8-t-cells: 1.90
- weight-endothelial: 1.70
- weight-cd4-t-cells: 1.60
- weight-myoepi-krt15: 1.40
- weight-myoepi-acta2: 1.30
- weight-invasive-tumor: 1.00
- weight-dcis-1: 1.00
- weight-dcis-2: 1.00
- weight-stromal: 1.00

Why this direction:
- It directly targets lowest-F1 and lowest-recall classes.
- It avoids over-penalizing already-strong tumor classes.
- It preserves optimization stability by using moderate boosts first, then escalating only where needed.

---

## 4. Next-Step Ablation Plan (single variable changes)

All runs keep:
- model vit
- head linear
- split-mode spatial
- same metadata path and split export policy
- best criterion weighted_f1 (0.5 lineage + 0.5 subtype)

### Run A: Weighted baseline (weights only)
Goal: check if class reweighting alone lifts subtype/hierarchical.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_linear_spatial_w1 \
  --output saved_models/e2e/vit_linear_spatial_w1/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --immune-weight 1.30 --subtype-weight 1.20 \
  --weight-perivascular-like 3.0 \
  --weight-macrophages-2 2.6 --weight-macrophages-1 2.2 \
  --weight-prolif-invasive-tumor 2.0 --weight-b-cells 2.0 --weight-cd8-t-cells 1.9 \
  --weight-endothelial 1.7 --weight-cd4-t-cells 1.6 \
  --weight-myoepi-krt15 1.4 --weight-myoepi-acta2 1.3
```

### Run B: Deferred reweight only
Goal: improve stability vs immediate heavy weighting.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_linear_spatial_w1_deferred \
  --output saved_models/e2e/vit_linear_spatial_w1_deferred/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --immune-weight 1.30 --subtype-weight 1.20 \
  --deferred-reweight-start 6 --deferred-reweight-ramp-epochs 5 \
  --weight-perivascular-like 3.0 \
  --weight-macrophages-2 2.6 --weight-macrophages-1 2.2 \
  --weight-prolif-invasive-tumor 2.0 --weight-b-cells 2.0 --weight-cd8-t-cells 1.9 \
  --weight-endothelial 1.7 --weight-cd4-t-cells 1.6 \
  --weight-myoepi-krt15 1.4 --weight-myoepi-acta2 1.3
```

### Run C: Focal only (same as baseline, no extra class weights)
Goal: test if hard-example focus helps weak classes without manual reweight complexity.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_linear_spatial_focal \
  --output saved_models/e2e/vit_linear_spatial_focal/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --focal-gamma 1.5
```

### Run D: Regularization stabilization
Goal: reduce overfitting while preserving minority gains.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_linear_spatial_reg \
  --output saved_models/e2e/vit_linear_spatial_reg/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-decay 5e-4 --label-smoothing 0.05 --grad-clip-norm 1.0
```

---

## 5. Evaluation Rules (accept/reject)

Use the same evaluation command style for each run and compare against ViT + Linear spatial baseline.

Accept an experiment only if at least one condition is met without major collapse elsewhere:
- Hierarchical accuracy +1.0 pp or more
- Subtype macro F1 +1.5 pp or more
- Perivascular-Like recall at least doubles from baseline

Reject or revise if:
- Lineage macro F1 drops by more than 1.0 pp
- Strong classes (DCIS_2 / Invasive_Tumor / Stromal) collapse significantly
- Validation curves become unstable across repeated runs

---

## 6. Immediate Recommendation

Proceed with ViT + Linear as the main branch.
Start with Run A (weighted baseline), then Run B (deferred reweight) for stability.
Keep MLP as a secondary branch only if a future regularized MLP run beats Linear on hierarchical accuracy and subtype macro F1.
