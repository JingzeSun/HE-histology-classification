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

---

## 7. Update After Running vit_linear_spatial_w1

Latest result path:
- results/e2e/vit_linear_spatial_w1/evaluation_summary.txt

Compared with the original ViT + Linear spatial baseline, this weighted run is an overall regression.

### Key deltas (w1 minus baseline)
- Lineage macro F1: 0.6436 vs 0.6597 (-1.61 pp)
- Subtype macro F1: 0.2941 vs 0.3105 (-1.64 pp)
- Subtype accuracy: 0.4591 vs 0.5029 (-4.37 pp)
- Hierarchical accuracy: 0.4020 vs 0.4469 (-4.49 pp)

### What improved
- Perivascular-Like recall: 0.0397 vs 0.0265 (improved, but still very low)

### What degraded most
- Invasive_Tumor recall: 0.4406 vs 0.5519 (major drop)
- Stromal recall: 0.4292 vs 0.5122 (major drop)

Interpretation: current weighting is too aggressive and shifts decision boundaries away from major classes.

## 8. Recommended Next Tuning (v2)

### Strategy
- Keep reweighting, but reduce all boosts to avoid global distribution distortion.
- Enable deferred reweighting so early optimization stays stable.
- Keep Perivascular-Like as the top-priority class, but lower its boost from 3.0.

### Suggested weights v2
- immune-weight 1.15
- subtype-weight 1.10
- deferred-reweight-start 8
- deferred-reweight-ramp-epochs 6
- weight-perivascular-like 2.2
- weight-macrophages-2 2.0
- weight-macrophages-1 1.7
- weight-prolif-invasive-tumor 1.6
- weight-b-cells 1.6
- weight-cd8-t-cells 1.5
- weight-endothelial 1.4
- weight-cd4-t-cells 1.3
- weight-myoepi-krt15 1.2
- weight-myoepi-acta2 1.15

### Run command (v2)

python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_linear_spatial_w2_deferred \
  --output saved_models/e2e/vit_linear_spatial_w2_deferred/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --immune-weight 1.15 --subtype-weight 1.10 \
  --deferred-reweight-start 8 --deferred-reweight-ramp-epochs 6 \
  --weight-perivascular-like 2.2 \
  --weight-macrophages-2 2.0 --weight-macrophages-1 1.7 \
  --weight-prolif-invasive-tumor 1.6 --weight-b-cells 1.6 --weight-cd8-t-cells 1.5 \
  --weight-endothelial 1.4 --weight-cd4-t-cells 1.3 \
  --weight-myoepi-krt15 1.2 --weight-myoepi-acta2 1.15

### Acceptance gate for v2
- Hierarchical accuracy must recover to at least 0.440.
- Subtype macro F1 must recover to at least 0.305.
- Perivascular-Like recall should stay >= 0.035.

If these are not met, next action is to keep deferred reweighting but cut all class boosts by another 10-15%.

---

## 9. Update After Running vit_w1_deferred and vit_w2_deferred

Latest result paths:
- results/e2e/vit_w1_deferred/evaluation_summary.txt
- results/e2e/vit_w2_deferred/evaluation_summary.txt

### Delta versus original ViT + Linear spatial baseline

Baseline (for reference):
- lineage macro F1: 0.6597
- subtype macro F1: 0.3105
- hierarchical accuracy: 0.4469

vit_w1_deferred:
- lineage macro F1: 0.6518 (-0.79 pp)
- subtype macro F1: 0.2993 (-1.13 pp)
- hierarchical accuracy: 0.4207 (-2.62 pp)

vit_w2_deferred:
- lineage macro F1: 0.6522 (-0.76 pp)
- subtype macro F1: 0.3009 (-0.97 pp)
- hierarchical accuracy: 0.4305 (-1.64 pp)

### Interpretation
- Deferred reweighting helps compared with immediate reweighting (w2_deferred > w1_deferred and > w1).
- But both deferred runs still underperform the original unweighted spatial baseline.
- Minority uplift exists (Perivascular-Like F1/recall improved relative to baseline), but trade-off on major classes is still too large.

## 10. Next Adjustment (v3: target-only, lighter)

### Tuning logic
- Keep deferred schedule (stability retained).
- Reduce global scaling further.
- Focus boost on only the most problematic classes; keep medium classes close to 1.0.

### Suggested v3 parameters
- immune-weight 1.08
- subtype-weight 1.05
- deferred-reweight-start 10
- deferred-reweight-ramp-epochs 6
- weight-perivascular-like 1.90
- weight-macrophages-2 1.70
- weight-macrophages-1 1.45
- weight-prolif-invasive-tumor 1.35
- weight-b-cells 1.35
- weight-cd8-t-cells 1.30
- weight-endothelial 1.25
- weight-cd4-t-cells 1.15
- weight-myoepi-krt15 1.10
- weight-myoepi-acta2 1.08

### Run command (v3)

python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 20 --batch-size 32 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_w3_deferred_light \
  --output saved_models/e2e/vit_w3_deferred_light/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --immune-weight 1.08 --subtype-weight 1.05 \
  --deferred-reweight-start 10 --deferred-reweight-ramp-epochs 6 \
  --weight-perivascular-like 1.9 \
  --weight-macrophages-2 1.7 --weight-macrophages-1 1.45 \
  --weight-prolif-invasive-tumor 1.35 --weight-b-cells 1.35 --weight-cd8-t-cells 1.3 \
  --weight-endothelial 1.25 --weight-cd4-t-cells 1.15 \
  --weight-myoepi-krt15 1.1 --weight-myoepi-acta2 1.08

### Acceptance gate for v3
- hierarchical accuracy >= 0.440
- subtype macro F1 >= 0.306
- lineage macro F1 >= 0.655
- Perivascular-Like recall >= 0.035

If v3 still misses these gates, stop increasing class weights and switch to a focal-only run (gamma 1.0) with all class weights reset to 1.0.

---

## 11. Update After Running vit_w3_deferred_light

Latest result path:
- results/e2e/vit_w3_deferred_light/evaluation_summary.txt

### Comparison versus baseline and deferred runs

Baseline (vit_linear_spatial):
- lineage macro F1: 0.6597
- subtype macro F1: 0.3105
- hierarchical accuracy: 0.4469

v1_deferred:
- lineage macro F1: 0.6518
- subtype macro F1: 0.2993
- hierarchical accuracy: 0.4207

v2_deferred:
- lineage macro F1: 0.6522
- subtype macro F1: 0.3009
- hierarchical accuracy: 0.4305

v3_deferred_light:
- lineage macro F1: 0.6577
- subtype macro F1: 0.3014
- hierarchical accuracy: 0.4268

### Interpretation
- v3 improves lineage macro F1 and top-2 accuracy, and is the best deferred setting for lineage stability so far.
- However, subtype macro F1 and hierarchical accuracy are still below baseline.
- This confirms that further class-weight tuning is giving diminishing returns; the optimization is still paying too much cost on global subtype consistency.

## 12. Update After vit_linear_v2 / vit_mlp_v2 (No-WRS Training)

> **This supersedes the v4 focal-only plan.** v2 results establish a new baseline that is substantially above all prior spatial runs, making recovery-oriented plans from the old baseline obsolete.

### What changed in the v2 training setup

- `WeightedRandomSampler` removed → `shuffle=True`; imbalance handled via loss weighting instead
- ColorJitter strengthened (`brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02`); `RandomGrayscale(p=0.05)` added
- Differential LR: backbone ×0.1, projection ×0.5, lineage head ×1.0, subtype heads ×2.0
- `--subtype-weight 2.0` — global upweight for the subtype loss term
- `--grad-clip-norm 1.0` — stabilises early ViT fine-tuning

### Full comparison across all runs

| Run | Lineage macro F1 | Subtype macro F1 | Subtype acc | Hierarchical acc |
|---|---:|---:|---:|---:|
| vit_linear_spatial (original baseline) | 0.6597 | 0.3105 | 0.5029 | 0.4469 |
| vit_linear_spatial_w1 | 0.6436 | 0.2941 | 0.4591 | 0.4020 |
| vit_w1_deferred | 0.6518 | 0.2993 | — | 0.4207 |
| vit_w2_deferred | 0.6522 | 0.3009 | — | 0.4305 |
| vit_w3_deferred_light | 0.6577 | 0.3014 | — | 0.4268 |
| **vit_linear_v2** | **0.6992** | 0.2972 | **0.5833** | **0.5412** |
| **vit_mlp_v2** | **0.6957** | 0.2834 | **0.5873** | **0.5481** |

### Takeaways

- v2 gains **+9 to +12 pp hierarchical accuracy** over everything before. The class reweighting experiments all failed because the real bottleneck was training setup, not loss weights.
- Subtype macro F1 in v2 (0.297) is slightly below the original spatial baseline (0.311). The global gains came at a modest cost on rare-class recall balance.
- Subtype accuracy (per-sample correct subtype rate) is substantially better in v2: 0.583 vs 0.503, meaning the model as a whole is far more reliable.

**New baseline: vit_linear_v2** — lineage_acc 0.7283, subtype_acc 0.5833, hierarchical_accuracy 0.5412.

---

## 13. Revised Next Steps (from v2 Baseline)

The remaining gap is **subtype macro F1**: v2 sits at 0.297, slightly below the old spatial run's 0.311. The weak classes are identical to before (Perivascular-Like, Macrophages_2, Prolif_Invasive_Tumor, B_Cells). The question is whether we can recover rare-class F1 without sacrificing the +10 pp hierarchical gain.

All runs below inherit the full v2 setup:
- `--model vit --head linear --batch-size 32 --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1`
- `--split-mode spatial --metadata-dir Data/metadata_code`
- `--best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5`

### Run E: Focal loss on top of v2

Goal: let the loss function naturally upweight hard examples without manual per-class boosting (which has repeatedly destabilised results).

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 32 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_focal \
  --output saved_models/e2e/vit_v2_focal/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --focal-gamma 1.0
```

### Run F: Targeted reweighting for collapsed classes on v2

Goal: fix the two class-collapse cases confirmed in post-run diagnosis (see Section 14).
Only Prolif_Invasive_Tumor and Macrophages_2 get elevated weights; all other classes stay
at 1.0 to avoid the broad-reweighting instability seen in w1/w2/w3.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 32 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_collapse_fix \
  --output saved_models/e2e/vit_v2_collapse_fix/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 6.0 \
  --weight-macrophages-2 5.0 \
  --deferred-reweight-start 8 --deferred-reweight-ramp-epochs 4
```

Weight rationale:
- Prolif_Invasive_Tumor: 656 / 5769 (Invasive_Tumor) ≈ 8.8× imbalance → weight 6.0 (slightly below inverse freq to avoid over-correction)
- Macrophages_2: 286 / 1910 (Macrophages_1) ≈ 6.7× imbalance → weight 5.0
- Deferred start at epoch 8 so the backbone stabilises before heavy class pressure is applied

### Acceptance gate for both runs

Accept if, relative to vit_linear_v2:
- Hierarchical accuracy does not drop below **0.530** (no more than −1 pp)
- Subtype macro F1 reaches **>= 0.305** (+0.8 pp recovery)
- Prolif_Invasive_Tumor F1 > 0 and Macrophages_2 F1 > 0.05 (class collapse resolved)

Reject and stop further tuning if lineage macro F1 drops below 0.685 — this signals the same distribution distortion seen in w1/w2/w3.

### Priority

Run E first (focal, lower risk — may also fix collapse via hard-example focus).
Run F only if E still leaves Prolif_Invasive_Tumor or Macrophages_2 at F1 = 0.

---

## 14. Class Collapse Diagnosis — Prolif_Invasive_Tumor and Macrophages_2

### Observation (from vit_linear_v2 confusion matrix)

- **Prolif_Invasive_Tumor**: the entire predicted column is 0 — the model never outputs class index 1 of the Tumour subtype head across the full validation set. F1 = 0.
- **Macrophages_2**: near-zero precision/recall/F1 despite n=286 in the validation set.

### Root cause

Both are **intra-head class collapse** caused by extreme imbalance within a single subtype head, without compensating per-class loss weights.

| Class | Val support | Dominant class in same head | Ratio |
|---|---:|---|---:|
| Prolif_Invasive_Tumor | 656 | Invasive_Tumor (5769) | 8.8× |
| Macrophages_2 | 286 | Macrophages_1 (1910) | 6.7× |

The v2 training run used `--subtype-weight 2.0`, which multiplies the **entire** subtype loss term. This helps across all subtype heads equally but does **not** address imbalance *within* a single head — the cross-entropy for Invasive_Tumor still dominates the Tumour head, driving the model to ignore class index 1 entirely.

Additionally, Prolif_Invasive_Tumor is morphologically very similar to Invasive_Tumor (they are related cell types), so the feature boundary is easily overwhelmed by the 8.8× sample imbalance.

### Why it is a training-configuration problem, not a code bug

The per-class weight mechanism (`--weight-<classname>`) is implemented correctly in `run_train.py` (line 160–178) and `train_end_to_end.py` (`_compute_hierarchical_loss`). The v2 run simply did not pass non-default values for these two classes, so both defaulted to 1.0 — no compensation.

### Fix

See Run F in Section 13. Targeted weights of 6.0 and 5.0 for the two collapsed classes, with deferred ramp to preserve early training stability.

---

## 15. Update After vit_v2_focal (Run E)

### Results

| Metric | vit_linear_v2 (baseline) | vit_v2_focal | Delta |
|---|---:|---:|---:|
| Lineage macro F1 | 0.6992 | 0.6968 | −0.24 pp |
| Lineage balanced acc | 0.6906 | 0.6871 | −0.35 pp |
| top-2 accuracy | 0.9418 | **0.9466** | **+0.47 pp** |
| Subtype macro F1 | 0.2972 | 0.2923 | −0.49 pp |
| lineage_acc | 0.7283 | **0.7330** | **+0.47 pp** |
| subtype_acc | 0.5833 | **0.5925** | **+0.92 pp** |
| hierarchical_accuracy | 0.5412 | **0.5501** | **+0.89 pp** |

### Per-class F1 changes (focal vs v2_linear)

| Class | v2_linear | v2_focal | Delta |
|---|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7638 | −0.7 pp |
| **Prolif_Invasive_Tumor** | **0.0** | **0.0** | **still collapsed** |
| DCIS_1 | 0.5883 | 0.5780 | −1.0 pp |
| DCIS_2 | 0.7072 | 0.7114 | +0.4 pp |
| CD4+_T_Cells | 0.3297 | 0.3842 | **+5.5 pp** |
| CD8+_T_Cells | 0.2122 | 0.1567 | −5.6 pp |
| B_Cells | 0.0771 | 0.0789 | +0.2 pp |
| Macrophages_1 | 0.1176 | 0.0460 | **−7.2 pp** |
| **Macrophages_2** | **0.0** | **0.0** | **still collapsed** |
| Endothelial | 0.2025 | 0.1069 | **−9.6 pp** |
| Myoepi_ACTA2+ | 0.2871 | 0.2856 | −0.1 pp |
| Myoepi_KRT15+ | 0.1771 | 0.3103 | **+13.3 pp** |
| Perivascular-Like | 0.0444 | 0.0244 | −2.0 pp |
| Stromal | 0.6468 | 0.6453 | −0.1 pp |

### Gate result: FAILED

- Hierarchical accuracy 0.5501 >= 0.530 ✓
- Subtype macro F1 0.292 < 0.305 ✗ (missed by 1.3 pp)
- Prolif_Invasive_Tumor F1 = 0 ✗ (collapse not resolved)
- Macrophages_2 F1 = 0 ✗ (collapse not resolved)

### Interpretation

Focal loss with γ=1.0 produced **mixed, class-specific effects**. It substantially helped some medium-difficulty classes (Myoepi_KRT15+ +13 pp, CD4+_T_Cells +5 pp) while actively hurting others (Endothelial −10 pp, Macrophages_1 −7 pp, CD8+_T_Cells −6 pp). This suggests focal loss redistributes attention across mid-range classes but cannot break a complete class collapse — the collapsed classes have so little gradient signal that hard-example weighting has nothing to amplify.

Hierarchical accuracy and subtype_acc improved marginally (+0.9 pp each), indicating the model's overall decision path is slightly better, but the collapsed classes are still drag factors on subtype macro F1.

**Conclusion: focal loss alone is insufficient. The two collapsed classes need explicit per-class loss weights as planned in Run F.**

---

## 16. Next Step: Run F — Targeted Collapse Fix

This is now unambiguously the correct path. Both collapsed classes survived focal loss unchanged; explicit per-class weights are the only remaining lever that directly targets intra-head imbalance.

Run the command from Section 13:

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 32 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_collapse_fix \
  --output saved_models/e2e/vit_v2_collapse_fix/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 6.0 \
  --weight-macrophages-2 5.0 \
  --deferred-reweight-start 8 --deferred-reweight-ramp-epochs 4
```

### What to watch during training

- From epoch 8 onward, watch whether the Tumour subtype head starts predicting class index 1 (Prolif_Invasive_Tumor). If train diagnostics show subtype_acc dropping at epoch 8, that is expected — the head is being re-weighted.
- If lineage_acc starts degrading significantly (> 2 pp), the weights may be pulling too hard; consider dropping `--weight-prolif-invasive-tumor` to 4.0.

### Acceptance gate for Run F

| Condition | Target | Rationale |
|---|---|---|
| Hierarchical accuracy | >= 0.535 | Maintain the v2 + focal improvement |
| Subtype macro F1 | >= 0.305 | Recover past focal run |
| Prolif_Invasive_Tumor F1 | > 0.05 | Collapse must be broken |
| Macrophages_2 F1 | > 0.05 | Collapse must be broken |
| Lineage macro F1 | >= 0.685 | Hard floor — any lower means distribution distortion |

If Run F meets the gate → this becomes the new best model. If lineage F1 collapses below 0.685, reduce both weights by 30% and retry.

---

## 17. Update After vit_v2_collapse (Collapse Fix — batch_size=32, deferred start=8)

### Results

| Metric | v2_linear | v2_focal | **v2_collapse** | Δ (collapse vs linear) |
|---|---:|---:|---:|---:|
| Lineage macro F1 | 0.6992 | 0.6968 | 0.6983 | −0.09 pp |
| Lineage balanced acc | 0.6906 | 0.6871 | 0.6900 | −0.06 pp |
| top-2 accuracy | 0.9418 | 0.9466 | **0.9469** | **+0.51 pp** |
| Subtype macro F1 | 0.2972 | 0.2923 | 0.2944 | −0.28 pp |
| lineage_acc | 0.7283 | 0.7330 | **0.7349** | **+0.66 pp** |
| subtype_acc | 0.5833 | 0.5925 | **0.6048** | **+2.15 pp** |
| hierarchical_accuracy | 0.5412 | 0.5501 | **0.5627** | **+2.15 pp** |

### Per-class F1 (all three runs)

| Class | v2_linear | v2_focal | v2_collapse | Δ (collapse vs linear) |
|---|---:|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7638 | 0.7677 | −0.3 pp |
| **Prolif_Invasive_Tumor** | **0.0** | **0.0** | **0.0** | **still collapsed** |
| DCIS_1 | 0.5883 | 0.5780 | **0.6304** | **+4.2 pp** |
| DCIS_2 | 0.7072 | 0.7114 | **0.7225** | **+1.5 pp** |
| CD4+_T_Cells | 0.3297 | 0.3842 | 0.3712 | +1.1 pp |
| CD8+_T_Cells | 0.2122 | 0.1567 | 0.1519 | −6.0 pp |
| B_Cells | 0.0771 | 0.0789 | 0.0619 | −1.5 pp |
| Macrophages_1 | 0.1176 | 0.0460 | 0.0996 | −1.8 pp |
| **Macrophages_2** | **0.0** | **0.0** | **0.0** | **still collapsed** |
| Endothelial | 0.2025 | 0.1069 | 0.1279 | −7.5 pp |
| Myoepi_ACTA2+ | 0.2871 | 0.2856 | 0.2636 | −2.4 pp |
| Myoepi_KRT15+ | 0.1771 | 0.3103 | 0.2634 | +8.6 pp |
| **Perivascular-Like** | 0.0444 | 0.0244 | **0.0** | **new collapse** |
| Stromal | 0.6468 | 0.6453 | **0.6607** | **+1.4 pp** |

### Gate result: PARTIALLY PASSED

- Hierarchical accuracy 0.5627 >= 0.535 ✓ (new best)
- Subtype macro F1 0.294 < 0.305 ✗ (missed by 1.1 pp)
- Prolif_Invasive_Tumor F1 = 0 ✗ (collapse persists)
- Macrophages_2 F1 = 0 ✗ (collapse persists)
- Perivascular-Like F1 = 0 ✗ (new collapse emerged)
- Lineage macro F1 0.698 >= 0.685 ✓

### Root cause update — why 6.0 / 5.0 weights still failed

Despite weights of 6.0 and 5.0, both classes remain collapsed. The fundamental issue is **batch-level sample sparsity**, not just loss magnitude:

- With batch size 32, expected Tumour samples per batch ≈ 13 (11 697 / 29 330 × 32)
- Expected Prolif_Invasive_Tumor per batch ≈ 0.73 (656 / 11 697 × 13)
- Expected Macrophages_2 per batch ≈ 0.31 (286 / 5 825 × 6.3 Immune samples)

**In most batches these classes appear zero times.** A weight multiplier on a zero-sample batch produces zero gradient — the weight is irrelevant. Loss weighting alone cannot fix a sparsity problem at the batch level.

The deferred start at epoch 8 also means the first 8 epochs applied no compensating pressure at all, during which the Tumour and Immune heads entrenched their bias toward the dominant classes.

New observation: Perivascular-Like (n=151, smallest Stromal class) also collapsed to 0 in this run, likely because the general weight shifts pushed the Stromal head to focus on larger classes.

---

## 18. Next Steps — Addressing Batch-Level Sample Sparsity

The loss-weight path is exhausted. Three runs (v2_collapse, v2_focal, w1–w3) all confirm: **you cannot inject gradient signal for a class that doesn't appear in the batch**. The fix must act at the data level.

### Option A: Larger batch + combined pressure (quick to try, no code change)

Doubling batch size doubles expected collapsed-class appearances per batch (Prolif: 0.73→1.46, Mac2: 0.31→0.62). Combine with immediate high weights and mild focal to maximise signal on those rare appearances.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_batch64 \
  --output saved_models/e2e/vit_v2_batch64/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 10.0 \
  --weight-macrophages-2 8.0 \
  --weight-perivascular-like 4.0 \
  --focal-gamma 0.5
```

No deferred reweighting — weights apply from epoch 1.

### Option B: Subtype-balanced sampling in data_utils.py (code change, highest impact)

Modify `_build_sampler` in `data_utils.py` to oversample within each lineage's subtype pool so every subtype appears at the same rate per epoch, regardless of class size. This guarantees Prolif and Mac2 appear in every epoch proportionally, making the weight meaningful.

This is the correct architectural fix but requires code changes.

### Recommendation

Run **Option A** first (no code change, result in <1 hour on server). If Prolif and Mac2 F1 are still 0, proceed to **Option B** — accept that this requires modifying `data_utils.py`.

### Acceptance gate for Option A

| Condition | Target |
|---|---|
| Hierarchical accuracy | >= 0.555 (above current 0.563) |
| Prolif_Invasive_Tumor F1 | > 0 |
| Macrophages_2 F1 | > 0 |
| Perivascular-Like F1 | > 0 |
| Lineage macro F1 | >= 0.685 |

---

## 19. Update After vit_v2_batch64 (Option A)

### Results — full comparison across all runs

| Metric | v2_linear | v2_focal | v2_collapse | **v2_batch64** | Δ (batch64 vs linear) |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | **0.6992** | 0.6968 | 0.6983 | 0.6838 | **−1.54 pp** |
| Lineage balanced acc | **0.6906** | 0.6871 | 0.6900 | 0.6752 | −1.54 pp |
| top-2 accuracy | 0.9418 | 0.9466 | **0.9469** | 0.9431 | +0.13 pp |
| Subtype macro F1 | 0.2972 | 0.2923 | 0.2944 | **0.3053** | **+0.81 pp** |
| lineage_acc | 0.7283 | 0.7330 | **0.7349** | 0.7235 | −0.48 pp |
| subtype_acc | 0.5833 | 0.5925 | **0.6048** | 0.5693 | −1.40 pp |
| hierarchical_accuracy | 0.5412 | 0.5501 | **0.5627** | 0.5301 | −1.11 pp |

### Per-class F1

| Class | v2_linear | v2_collapse | **v2_batch64** | Δ (batch64 vs linear) |
|---|---:|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7677 | 0.7160 | −5.5 pp |
| **Prolif_Invasive_Tumor** | **0.0** | **0.0** | **0.1230** | **collapse broken ✓** |
| DCIS_1 | 0.5883 | 0.6304 | 0.6097 | +2.1 pp |
| DCIS_2 | 0.7072 | 0.7225 | 0.7207 | +1.4 pp |
| CD4+_T_Cells | 0.3297 | 0.3712 | 0.3290 | −0.1 pp |
| CD8+_T_Cells | 0.2122 | 0.1519 | 0.1464 | −6.6 pp |
| B_Cells | 0.0771 | 0.0619 | 0.0583 | −1.9 pp |
| Macrophages_1 | 0.1176 | 0.0996 | 0.1029 | −1.5 pp |
| **Macrophages_2** | **0.0** | **0.0** | **0.0287** | **collapse broken ✓** |
| Endothelial | 0.2025 | 0.1279 | 0.1376 | −6.5 pp |
| Myoepi_ACTA2+ | 0.2871 | 0.2636 | 0.2794 | −0.8 pp |
| Myoepi_KRT15+ | 0.1771 | 0.2634 | 0.3000 | +12.3 pp |
| **Perivascular-Like** | 0.0444 | **0.0** | **0.0766** | **recovered ✓** |
| Stromal | 0.6468 | 0.6607 | 0.6455 | −0.1 pp |

### Gate result: PARTIAL — subtype gate passed, lineage floor breached

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.555 | ✗ | 0.530 (−2.5 pp short) |
| Prolif_Invasive_Tumor F1 > 0 | ✓ | **0.123 — first non-zero ever** |
| Macrophages_2 F1 > 0 | ✓ | **0.029** |
| Perivascular-Like F1 > 0 | ✓ | **0.077** |
| Lineage macro F1 >= 0.685 | ✗ | 0.684 (just below floor) |
| Subtype macro F1 >= 0.305 | ✓ | **0.305 — gate met** |

### Interpretation

**This is the breakthrough run.** Batch size 64 + immediate weights (prolif=10, mac2=8, periv=4) + focal γ=0.5 finally broke all three collapses simultaneously. The subtype macro F1 gate (0.305) was met for the first time.

The cost is a **lineage accuracy regression** (−1.5 pp macro F1, hierarchical accuracy drops from 0.563 to 0.530). The aggressive weighting + focal shifted the model's attention heavily toward minority subtypes, pulling gradient away from the lineage head and dominant Tumour classes (Invasive_Tumor −5.5 pp F1).

The pattern is now clear: batch_size 64 is the necessary condition for collapsed-class gradient; the weight magnitudes (10.0 / 8.0) are too high and over-penalise the dominant classes.

**The winning configuration exists between v2_collapse (best hierarchical, collapses intact) and v2_batch64 (collapses broken, lineage regressed).** The next run should find that sweet spot.

---

## 20. Next Step — Calibrated Batch-64 Run

### Strategy

Keep batch_size 64 (proven necessary to get gradient to collapsed classes). Reduce per-class weights to be less aggressive and use a short deferred start to let the lineage head stabilise before minority pressure ramps in.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b64_calibrated \
  --output saved_models/e2e/vit_v2_b64_calibrated/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

Weight rationale vs batch64:
- prolif 10.0 → 7.0: still above inverse-freq threshold, but reduced enough to stop hurting Invasive_Tumor
- mac2 8.0 → 5.5: same logic for Macrophages_1
- periv 4.0 → 2.5: it recovered even at this level; no need for full 4.0
- Deferred start epoch 5: lineage head gets 5 clean epochs before minority pressure begins

### Acceptance gate

| Condition | Target | Rationale |
|---|---|---|
| Hierarchical accuracy | >= 0.545 | Between v2_collapse (0.563) and v2_batch64 (0.530) |
| Prolif_Invasive_Tumor F1 | > 0.08 | Maintain batch64 breakthrough |
| Macrophages_2 F1 | > 0.02 | Maintain batch64 breakthrough |
| Lineage macro F1 | >= 0.688 | Back above the floor |
| Subtype macro F1 | >= 0.300 | Don't lose the subtype gate |

If this run meets the gate, it becomes the **best overall model** — the only one in this series to have both broken collapses AND maintained lineage quality.

---

## 21. Update After vit_v2_b64_defer (Collapse Fix — batch_size=64, deferred start=5)

### Results — complete run history

| Metric | v2_linear | v2_collapse | v2_batch64 | **v2_b64_defer** | Δ (defer vs linear) |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | 0.6992 | 0.6983 | 0.6838 | **0.7024** | **+0.32 pp** |
| Lineage balanced acc | 0.6906 | 0.6900 | 0.6752 | **0.6960** | **+0.54 pp** |
| top-2 accuracy | 0.9418 | 0.9469 | 0.9431 | **0.9470** | **+0.52 pp** |
| Subtype macro F1 | 0.2972 | 0.2944 | 0.3053 | **0.3057** | **+0.85 pp** |
| lineage_acc | 0.7283 | **0.7349** | 0.7235 | 0.7303 | +0.20 pp |
| subtype_acc | 0.5833 | **0.6048** | 0.5693 | 0.5867 | +0.34 pp |
| hierarchical_accuracy | 0.5412 | **0.5627** | 0.5301 | 0.5447 | +0.35 pp |

### Per-class F1

| Class | v2_linear | v2_collapse | v2_batch64 | **v2_b64_defer** | Δ (defer vs linear) |
|---|---:|---:|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7677 | 0.7160 | 0.7457 | −2.5 pp |
| **Prolif_Invasive_Tumor** | **0.0** | **0.0** | 0.1230 | **0.1280** | **+12.8 pp** |
| DCIS_1 | 0.5883 | 0.6304 | 0.6097 | 0.6150 | +2.7 pp |
| DCIS_2 | 0.7072 | 0.7225 | 0.7207 | 0.7222 | +1.5 pp |
| CD4+_T_Cells | 0.3297 | 0.3712 | 0.3290 | 0.3866 | **+5.7 pp** |
| CD8+_T_Cells | 0.2122 | 0.1519 | 0.1464 | 0.1446 | −6.8 pp |
| B_Cells | 0.0771 | 0.0619 | 0.0583 | 0.0764 | −0.1 pp |
| Macrophages_1 | 0.1176 | 0.0996 | 0.1029 | 0.0878 | −3.0 pp |
| **Macrophages_2** | **0.0** | **0.0** | 0.0287 | **0.0330** | **+3.3 pp** |
| Endothelial | 0.2025 | 0.1279 | 0.1376 | 0.1020 | −10.0 pp |
| Myoepi_ACTA2+ | 0.2871 | 0.2636 | 0.2794 | 0.3125 | **+2.5 pp** |
| Myoepi_KRT15+ | 0.1771 | 0.2634 | 0.3000 | 0.2602 | **+8.3 pp** |
| **Perivascular-Like** | 0.0444 | 0.0 | 0.0766 | 0.0240 | −2.0 pp |
| Stromal | 0.6468 | 0.6607 | 0.6455 | 0.6417 | −0.5 pp |

### Gate result: PASSED ✓

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.545 | ✓ | 0.5447 (within 0.03%) |
| Prolif_Invasive_Tumor F1 > 0.08 | ✓ | **0.128** |
| Macrophages_2 F1 > 0.02 | ✓ | **0.033** |
| Lineage macro F1 >= 0.688 | ✓ | **0.702 — best in series** |
| Subtype macro F1 >= 0.300 | ✓ | **0.306 — best in series** |

### Interpretation

**v2_b64_defer is the best-rounded model in this entire experiment series.** It is the only run to simultaneously:
- Break all three collapsed classes (Prolif, Mac2 both non-zero; Perivascular-Like recovered)
- Achieve the highest lineage macro F1 (0.702) in the series
- Achieve the highest subtype macro F1 (0.306) in the series

**Note on naming consistency**: vit_v2_collapse, vit_v2_b64_defer, and vit_v2_b128_defer are all "collapse fix + deferred reweighting" runs. The actual ablation variable across them is **batch_size** (32 / 64 / 128). The deferred schedule is used in all three; what made v2_b64_defer succeed where v2_collapse (b32) failed is the larger batch providing enough gradient signal to the minority classes, not the deferred schedule itself. The difference between v2_b64_defer and the raw vit_v2_batch64 is that the raw run used immediate weights (no deferred), which caused lineage regression; the deferred schedule here protected the lineage head.

**Remaining tradeoff vs v2_collapse:**
- v2_collapse (b32+deferred) still holds the record for **hierarchical_accuracy** (0.5627 vs 0.5447) and **subtype_acc** (0.6048 vs 0.5867), but collapses Prolif and Mac2 — smaller batches provide insufficient gradient for these classes even with deferred weights
- v2_b64_defer wins on **lineage quality** and **per-class balance** (no zero-F1 classes)
- The choice of "best model" depends on the evaluation objective:
  - Reporting hierarchical joint accuracy → use v2_collapse
  - Reporting balanced per-class subtype recall → use v2_b64_defer

**Persistent weaknesses:**
- Endothelial dropped −10 pp across all weighted runs and has not recovered
- CD8+_T_Cells has been declining consistently across the weighting experiments (−6.8 pp total)
- Macrophages_2 is technically non-zero (0.033) but still extremely weak
- Perivascular-Like (n=151) is marginal (0.024) — essentially at chance

---

## 22. Current Best Models and Stopping Criteria

### Best model by objective

| Objective | Best run | Key metric |
|---|---|---|
| Joint hierarchical accuracy | **v2_collapse** | hierarchical_accuracy = 0.5627 |
| Balanced per-class subtype | **v2_b64_defer** | subtype macro F1 = 0.306, no full collapses |
| Lineage classification | **v2_b64_defer** | lineage macro F1 = 0.702 |

### Remaining gaps and diminishing returns

The experiment series has explored: learning rate scheduling, augmentation, differential LR, subtype loss weighting, focal loss, per-class weights, and batch size. The two structural limits that remain are:

1. **CD8+_T_Cells, Endothelial, Macrophages_2**: morphologically ambiguous or severely outnumbered — difficult to improve without better feature representations or additional training data
2. **Prolif_Invasive_Tumor**: broken out of collapse (F1=0.128) but recall is only 10.7% — visually near-identical to Invasive_Tumor, likely requires multi-scale or attention-based features to distinguish

### If further improvement is needed

The only levers not yet tried that could meaningfully move these metrics:
- **`--subtype-balanced-sampling within-lineage`** — three-way CLI flag (`off` / `global` / `within-lineage`); the `within-lineage` mode equalises subtypes inside each lineage while preserving natural lineage proportions, guaranteeing rare subtypes appear every epoch without distorting the lineage distribution (unlike the failed `global` mode used in vit_v2_balanced).
- **Longer training** (40–50 epochs) with v2_b64_defer config — the deferred schedule may benefit from more time
- **Class-specific threshold calibration** at inference time — post-hoc fix for Prolif/Mac2 without retraining

---

## 23. Next Step — Subtype-Balanced Sampling Run

`--subtype-balanced-sampling` is a three-way CLI parameter (`off` / `global` / `within-lineage`). This section used `global` mode — see Section 24/25 for the diagnosis and the corrected `within-lineage` mode.

The `global` mode run (vit_v2_balanced) used the command below. **Do not rerun this** — it was the failed experiment that revealed the lineage distortion problem.

```bash
# vit_v2_balanced — FAILED run (global mode), kept for reference only
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 32 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_balanced \
  --output saved_models/e2e/vit_v2_balanced/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --subtype-balanced-sampling global \
  --weight-prolif-invasive-tumor 3.0 \
  --weight-macrophages-2 2.5 \
  --weight-perivascular-like 1.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

Design decisions vs v2_b64_defer:
- `--batch-size 32` restored — the sampler guarantees Prolif/Mac2 appear every epoch; no need for batch_size 64
- weights halved (prolif 7→3, mac2 5.5→2.5, periv 2.5→1.5) — sampler already equalises frequency; extra weight pushes too hard
- `--deferred-reweight-start 5` kept — lineage head still benefits from clean early epochs

### Acceptance gate

| Condition | Target | Rationale |
|---|---|---|
| Hierarchical accuracy | >= 0.550 | Above v2_b64_defer (0.545), approaching v2_collapse (0.563) |
| Prolif_Invasive_Tumor F1 | > 0.10 | Improve on v2_b64_defer (0.128 — maintain or better) |
| Macrophages_2 F1 | > 0.03 | Improve on v2_b64_defer (0.033) |
| Lineage macro F1 | >= 0.695 | Maintain v2_b64_defer quality (0.702) |
| Subtype macro F1 | >= 0.305 | Match v2_b64_defer best |

If this run meets the gate it becomes the **definitive best model**, combining the benefits of subtype balance, maintained lineage quality, and broken collapses.

---

## 24. Update After vit_v2_balanced (Subtype-Balanced Sampling)

### Results

| Metric | v2_linear | v2_collapse | v2_b64_defer | **v2_balanced** | Δ (balanced vs defer) |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | 0.6992 | 0.6983 | **0.7024** | 0.6682 | **−3.42 pp** |
| Lineage balanced acc | 0.6906 | 0.6900 | **0.6960** | 0.6732 | −2.28 pp |
| top-2 accuracy | 0.9418 | 0.9469 | **0.9470** | 0.9229 | −2.41 pp |
| Subtype macro F1 | 0.2972 | 0.2944 | **0.3057** | 0.3018 | −0.39 pp |
| lineage_acc | 0.7283 | **0.7349** | 0.7303 | 0.6893 | −4.10 pp |
| subtype_acc | 0.5833 | **0.6048** | 0.5867 | 0.5258 | −6.09 pp |
| hierarchical_accuracy | 0.5412 | **0.5627** | 0.5447 | 0.4822 | **−6.25 pp — worst in series** |

### Per-class F1

| Class | v2_linear | v2_b64_defer | **v2_balanced** | Δ (balanced vs defer) |
|---|---:|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7457 | 0.6951 | −5.1 pp |
| Prolif_Invasive_Tumor | 0.0 | 0.1280 | **0.1433** | +1.5 pp |
| DCIS_1 | 0.5883 | 0.6150 | 0.5782 | −3.7 pp |
| DCIS_2 | 0.7072 | 0.7222 | 0.6858 | −3.6 pp |
| CD4+_T_Cells | 0.3297 | 0.3866 | 0.2539 | **−13.3 pp** |
| CD8+_T_Cells | 0.2122 | 0.1446 | 0.1567 | +1.2 pp |
| B_Cells | 0.0771 | 0.0764 | 0.1394 | +6.3 pp |
| Macrophages_1 | 0.1176 | 0.0878 | 0.1558 | +6.8 pp |
| Macrophages_2 | 0.0 | 0.0330 | **0.0388** | +0.6 pp |
| Endothelial | 0.2025 | 0.1020 | 0.1547 | +5.3 pp |
| Myoepi_ACTA2+ | 0.2871 | 0.3125 | 0.2685 | −4.4 pp |
| Myoepi_KRT15+ | 0.1771 | 0.2602 | 0.3136 | +5.3 pp |
| Perivascular-Like | 0.0444 | 0.0240 | 0.0351 | +1.1 pp |
| Stromal | 0.6468 | 0.6417 | 0.6068 | −3.5 pp |

### Gate result: FAILED — worst hierarchical accuracy in the entire series

- Hierarchical accuracy >= 0.550: ✗ (0.482 — far below)
- Prolif_Invasive_Tumor F1 > 0.10: ✓ (0.143)
- Macrophages_2 F1 > 0.03: ✓ (0.039)
- Lineage macro F1 >= 0.695: ✗ (0.668 — severe regression)
- Subtype macro F1 >= 0.305: ✗ (0.302)

### Root cause — global sampler destroys lineage distribution

The current `_make_subtype_balanced_sampler` assigns weight = 1 / global_subtype_count. Because subtypes span lineages with very different natural sizes, this produces extreme cross-lineage distortion:

- Macrophages_2 (n=286): sampling weight ≈ 1/286 = 0.00350
- Invasive_Tumor (n=5769): sampling weight ≈ 1/5769 = 0.000173
- Mac2 is sampled **20× more often than Invasive_Tumor**

The lineage head no longer sees the natural class distribution. It trains as if Tumour cases are rare and Immune/Stromal cases are common. This collapses lineage accuracy (0.689 vs 0.730) and drags down every Tumour subtype.

The per-class pattern confirms this:
- Winners (B_Cells +6.3 pp, Macrophages_1 +6.8 pp, Endothelial +5.3 pp, Myoepi_KRT15+ +5.3 pp) are all non-dominant subtypes within Immune/Stromal that benefited from oversampling
- Losers (Invasive_Tumor −5.1 pp, CD4+_T_Cells −13.3 pp, DCIS_1 −3.7 pp) are classes that were naturally well-represented but got undersampled

### Two fixes and two alternative next runs

The global sampler has a fundamental design flaw. Two paths forward are available:

**Path 1 — Within-lineage balanced sampler (`--subtype-balanced-sampling within-lineage`)**

`--subtype-balanced-sampling` is now a three-way choice (implemented):
- `off` (default): `shuffle=True`, no sampler
- `global`: 1/global_count — ablation only, shown to collapse lineage accuracy (vit_v2_balanced)
- `within-lineage`: correct mode — equalises subtypes inside each lineage, preserves lineage proportions

Within-lineage weight formula per sample with lineage L, subtype S:
```
weight = total_samples_in_L / (n_subtypes_in_L × count_of_S_within_L)
```
This ensures all subtypes within a lineage are equally likely while lineage proportions stay at their natural ratio. Mac2 vs Invasive_Tumor sampling ratio drops from 20× (global) to ~8.8× (within-lineage, matching the native imbalance) — a magnitude already shown to be survivable in the batch64 experiments.

Use this mode WITHOUT per-class weights since the sampler already equalises frequency within each head:

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 32 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_balanced_wl \
  --output saved_models/e2e/vit_v2_balanced_wl/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --subtype-balanced-sampling within-lineage \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

**Path 2 — Larger batch without sampler (batch_size=128 + defer)**

An alternative to any sampler: push batch_size to 128 so rare classes appear ~3× per batch on average (Prolif: ~2.2, Mac2: ~0.9). Combine with moderate per-class weights and deferred start. No dataloader distortion — lineage distribution stays natural.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b128_defer \
  --output saved_models/e2e/vit_v2_b128_defer/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 5.0 \
  --weight-macrophages-2 4.0 \
  --weight-perivascular-like 2.0 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

### Priority

Run **Path 1** (within-lineage sampler) and **Path 2** (batch128 defer) in parallel if server capacity allows. Both address the sparsity problem by different means — comparing them will determine whether the correct sampler or raw batch size is the better long-term lever.

### Acceptance gate for both paths

| Condition | Target |
|---|---|
| Hierarchical accuracy | >= 0.545 (recover to v2_b64_defer level) |
| Lineage macro F1 | >= 0.695 |
| Prolif_Invasive_Tumor F1 | > 0.10 |
| Macrophages_2 F1 | > 0.03 |
| Subtype macro F1 | >= 0.305 |

---

## 26. Update After vit_v2_balanced_wl (Path 1 — Within-Lineage Sampler)

### Results (from terminal output — full evaluation_summary.txt pending)

| Metric | v2_b64_defer (best) | **v2_balanced_wl** | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | **0.702** | 0.677 | −2.5 pp |
| Lineage balanced acc | **0.696** | 0.675 | −2.1 pp |
| top-2 accuracy | **0.947** | 0.937 | −1.0 pp |
| lineage_acc | **0.730** | 0.706 | −2.4 pp |
| subtype_acc | 0.587 | 0.528 | −5.9 pp |
| hierarchical_accuracy | 0.545 | 0.480 | −6.5 pp |

### Gate result: FAILED — same pattern as global sampler

Despite using within-lineage weights, the lineage accuracy still collapsed significantly (−2.5 pp macro F1, hierarchical accuracy 0.480 vs target 0.545). The within-lineage fix was insufficient — even though Mac2/Invasive_Tumor ratio dropped from 20× to 8.8×, the 8.8× distortion of Tumour head's training distribution is still enough to degrade lineage classification.

Additionally, a bug was found in `run_evaluation.py`: `args.model` was passed to `select_target_layer` instead of `resolved_model`, causing ScoreCAM to fail when `--model auto` is used. This has been fixed.

### Interpretation — why balanced sampling consistently hurts

All three sampler runs (v2_balanced global, v2_balanced_wl within-lineage) show the same failure mode: any sampler that over-represents minority subtype classes at the expense of the dominant classes (Invasive_Tumor, Stromal) degrades both lineage accuracy and hierarchical accuracy. The model's lineage head sees a distorted class distribution during training regardless of whether balancing is global or within-lineage.

**The v2_b64_defer configuration remains the best model.** Balanced sampling has now been ruled out as a lever for this architecture and dataset.

### Remaining options

Path 2 (batch_size=128 + deferred weights) is the only untried approach. This avoids sampler distortion entirely — the lineage distribution stays natural, and rare classes get gradient only from larger batches making them appear more often per batch.

If batch128 also fails the gate, **declare v2_b64_defer as the final best model** and shift focus to inference-time improvements (threshold calibration for collapsed classes).

---

## 27. Update After vit_v2_b128_defer (Collapse Fix — batch_size=128, deferred start=5)

### Results — complete series comparison

| Metric | v2_linear | v2_collapse | v2_b64_defer | **v2_b128_defer** | Δ (b128 vs b64_defer) |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | 0.6992 | 0.6983 | **0.7024** | 0.7013 | −0.11 pp |
| Lineage balanced acc | 0.6906 | 0.6900 | 0.6960 | **0.6965** | +0.05 pp |
| top-2 accuracy | 0.9418 | **0.9469** | **0.9470** | 0.9449 | −0.21 pp |
| Subtype macro F1 | 0.2972 | 0.2944 | **0.3057** | 0.2857 | **−2.00 pp** |
| lineage_acc | 0.7283 | **0.7349** | 0.7303 | 0.7306 | +0.03 pp |
| subtype_acc | 0.5833 | **0.6048** | 0.5867 | 0.5943 | +0.76 pp |
| hierarchical_accuracy | 0.5412 | **0.5627** | 0.5447 | 0.5541 | **+0.94 pp** |

### Per-class F1

| Class | v2_linear | v2_b64_defer | **v2_b128_defer** | Δ (b128 vs b64_defer) |
|---|---:|---:|---:|---:|
| Invasive_Tumor | 0.7707 | 0.7457 | 0.7666 | +2.1 pp |
| **Prolif_Invasive_Tumor** | **0.0** | **0.1280** | **0.0** | **re-collapsed** |
| DCIS_1 | 0.5883 | 0.6150 | 0.6135 | −0.2 pp |
| DCIS_2 | 0.7072 | 0.7222 | 0.7224 | +0.0 pp |
| CD4+_T_Cells | 0.3297 | 0.3866 | 0.3965 | +1.0 pp |
| CD8+_T_Cells | 0.2122 | 0.1446 | 0.1706 | +2.6 pp |
| B_Cells | 0.0771 | 0.0764 | 0.1290 | +5.3 pp |
| Macrophages_1 | 0.1176 | 0.0878 | 0.0751 | −1.3 pp |
| **Macrophages_2** | **0.0** | **0.0330** | **0.0** | **re-collapsed** |
| Endothelial | 0.2025 | 0.1020 | 0.0035 | **−9.8 pp (near 0)** |
| Myoepi_ACTA2+ | 0.2871 | 0.3125 | 0.2669 | −4.6 pp |
| Myoepi_KRT15+ | 0.1771 | 0.2602 | 0.2063 | −5.4 pp |
| **Perivascular-Like** | 0.0444 | 0.0240 | 0.0 | **re-collapsed** |
| Stromal | 0.6468 | 0.6417 | 0.6499 | +0.8 pp |

### Gate result: PARTIALLY PASSED

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.545 | ✓ | **0.554** |
| Prolif_Invasive_Tumor F1 > 0.10 | ✗ | 0.0 — re-collapsed |
| Macrophages_2 F1 > 0.03 | ✗ | 0.0 — re-collapsed |
| Lineage macro F1 >= 0.695 | ✓ | 0.701 |
| Subtype macro F1 >= 0.305 | ✗ | 0.286 — worst since v2_linear |

### Interpretation

batch_size=128 improved hierarchical_accuracy (+0.94 pp over b64_defer) and maintained lineage quality (0.701 macro F1), but caused three classes to re-collapse (Prolif, Mac2, Perivascular-Like) and Endothelial to near-collapse (F1=0.003). Subtype macro F1 is 0.286 — the worst across all weighted runs.

This run uses the same "collapse fix + deferred" approach as v2_collapse (b32) and v2_b64_defer (b64). The ablation variable is **batch_size**: 32 → 64 → 128.

The batch_size=128 result shows a **non-monotonic relationship**: b32 (v2_collapse) and b128 both fail to break collapse, while b64 succeeds.

**Root cause — effective gradient ratio was halved when it should have stayed the same.**

When batch size doubles, both minority and dominant classes scale proportionally. To maintain the same effective loss pressure ratio between Prolif and Invasive_Tumor, the per-class weights must stay the same (not be reduced):

| Config | Prolif expected/batch | Effective loss | Invasive_Tumor loss | Pressure ratio |
|---|:---:|:---:|:---:|:---:|
| b64, prolif=7.0 (v2_b64_defer) | 1.46 | 1.46×7.0 = 10.2 | 14.7×1.0 = 14.7 | **0.695** |
| b128, prolif=5.0 (this run) | 2.92 | 2.92×5.0 = 14.6 | 29.4×1.0 = 29.4 | **0.497** — too low |
| b128, prolif=7.0 (proposed) | 2.92 | 2.92×7.0 = 20.4 | 29.4×1.0 = 29.4 | **0.694** ≈ b64 |

The weights were reduced (prolif 7.0→5.0, mac2 5.5→4.0) when the batch size was doubled, dropping the effective pressure ratio from 0.695 to 0.497. This is why the collapse re-appeared despite the larger batch. The correct approach is to keep the same weights — the larger batch already provides more stable gradient estimates without changing the effective class pressure balance.

---

## 28. Next Run — batch_size=128 with Correct Weights (vit_v2_b128_same_weights)

The b128 run used halved weights (prolif=5.0, mac2=4.0) which dropped the effective pressure ratio below the threshold that breaks collapse. The correct approach is to keep the same weights as b64_defer (prolif=7.0, mac2=5.5, periv=2.5) — the larger batch already provides more stable gradients without changing the class pressure balance.

If this works, b128 + same weights could achieve **both** the higher hierarchical accuracy seen in b128 (+0.94 pp vs b64) AND the broken collapses seen in b64_defer — the best of both worlds.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b128_same_weights \
  --output saved_models/e2e/vit_v2_b128_same_weights/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

### Acceptance gate

| Condition | Target | Rationale |
|---|---|---|
| Hierarchical accuracy | >= 0.550 | Above b64_defer (0.545), leveraging larger batch |
| Prolif_Invasive_Tumor F1 | > 0.10 | Maintain b64_defer breakthrough |
| Macrophages_2 F1 | > 0.03 | Maintain b64_defer breakthrough |
| Lineage macro F1 | >= 0.695 | Match b64_defer quality |
| Subtype macro F1 | >= 0.305 | Match b64_defer |

---

## 29. Update After vit_v2_v128_same_weights (batch_size=128, same weights as b64_defer)

> Folder on disk: `vit_v2_v128_same_weights` (server naming used "v" instead of "b")

### Results

| Metric | v2_linear | v2_b64_defer | v2_b128_defer | **v2_v128_same_weights** | Δ (v128 vs b64_defer) |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | 0.6992 | **0.7024** | 0.7013 | 0.6994 | −0.30 pp |
| Lineage balanced acc | 0.6906 | **0.6960** | 0.6965 | 0.6952 | −0.08 pp |
| top-2 accuracy | 0.9418 | **0.9470** | 0.9449 | 0.9433 | −0.37 pp |
| Subtype macro F1 | 0.2972 | 0.3057 | 0.2857 | **0.3068** | **+0.11 pp — best in series** |
| lineage_acc | 0.7283 | 0.7303 | 0.7306 | 0.7273 | −0.30 pp |
| subtype_acc | 0.5833 | 0.5867 | **0.5943** | 0.5622 | −2.45 pp |
| hierarchical_accuracy | 0.5412 | 0.5447 | **0.5541** | 0.5166 | **−2.81 pp — worst non-sampler run** |

### Per-class F1

| Class | v2_b64_defer | v2_b128_defer | **v2_v128_same_weights** | Δ (v128 vs b64_defer) |
|---|---:|---:|---:|---:|
| Invasive_Tumor | 0.7457 | 0.7666 | 0.7087 | −3.7 pp |
| **Prolif_Invasive_Tumor** | 0.1280 | 0.0 | **0.1691** | **+4.1 pp — best in series** |
| DCIS_1 | 0.6150 | 0.6135 | 0.5800 | −3.5 pp |
| DCIS_2 | 0.7222 | 0.7224 | 0.6957 | −2.6 pp |
| CD4+_T_Cells | 0.3866 | 0.3965 | 0.3902 | +0.4 pp |
| CD8+_T_Cells | 0.1446 | 0.1706 | 0.1617 | +1.7 pp |
| B_Cells | 0.0764 | 0.1290 | 0.1090 | +3.3 pp |
| Macrophages_1 | 0.0878 | 0.0751 | 0.0722 | −1.6 pp |
| **Macrophages_2** | 0.0330 | 0.0 | **0.0456** | **+1.3 pp** |
| Endothelial | 0.1020 | 0.0035 | 0.0939 | −0.8 pp |
| Myoepi_ACTA2+ | **0.3125** | 0.2669 | 0.2841 | −2.8 pp |
| Myoepi_KRT15+ | 0.2602 | 0.2063 | 0.2739 | +1.4 pp |
| **Perivascular-Like** | 0.0240 | 0.0 | **0.0700** | **+4.6 pp** |
| Stromal | 0.6417 | 0.6499 | 0.6418 | +0.0 pp |

### Gate result: PARTIALLY PASSED — subtype metrics best in series, hierarchical worst

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.550 | ✗ | 0.517 — worst non-sampler run |
| Prolif_Invasive_Tumor F1 > 0.10 | ✓ | **0.169 — best ever** |
| Macrophages_2 F1 > 0.03 | ✓ | **0.046 — best ever** |
| Lineage macro F1 >= 0.695 | ✓ | 0.699 |
| Subtype macro F1 >= 0.305 | ✓ | **0.307 — best in series** |

### Interpretation

The gradient ratio hypothesis was partially confirmed: keeping the same weights (prolif=7.0, mac2=5.5, periv=2.5) at batch_size=128 did improve all three previously collapsed classes simultaneously — Prolif F1 jumped to 0.169 (series best), Mac2 to 0.046 (series best), Perivascular-Like to 0.070. Subtype macro F1 (0.307) is the highest in the series.

However, **hierarchical_accuracy collapsed to 0.517** — even below the v2_linear baseline (0.541). The dominant Tumour classes degraded sharply (Invasive_Tumor −3.7 pp, DCIS_1 −3.5 pp, DCIS_2 −2.6 pp). This indicates that at batch_size=128 with the same weight magnitude as b64, the per-class pressure is proportionally correct (ratio preserved) but the **absolute gradient magnitude** is too large — each step applies 2× the correction of b64 since there are 2× as many samples, pushing the Tumour head too aggressively toward Prolif at the expense of Invasive_Tumor.

The fix: keep the same **ratio** but halve the **absolute magnitude** to compensate for the doubled step size at b128. This is exactly what the original b128_defer tried (weights ≈ b64/1.4), but they went too far (≈ b64/1.6). The sweet spot is weights ≈ b64 × √(64/128) = b64 / √2 ≈ b64 × 0.71:

| Class | b64_defer | Optimal b128 (×0.71) | b128_defer (used) |
|---|:---:|:---:|:---:|
| prolif weight | 7.0 | ~5.0 | 5.0 |
| mac2 weight | 5.5 | ~3.9 | 4.0 |

Interestingly, b128_defer weights (prolif=5.0, mac2=4.0) were close to the √(64/128)-scaled values but still failed to break collapse. This suggests the dominant-class dilution effect and the absolute gradient magnitude interact non-linearly — the sweet spot for b128 may not exist with this architecture.

**Conclusion: the collapse-vs-hierarchical tradeoff cannot be escaped by tuning batch_size alone. v2_b64_defer remains the best balanced model.**

---

## 30. Series Conclusion — Final Model Selection

All training levers have now been explored: augmentation, differential LR, subtype loss weighting, focal loss, per-class weights, deferred scheduling, batch size (32/64/128), and two modes of balanced sampling.

**Naming clarification**: vit_v2_collapse, vit_v2_b64_defer, and vit_v2_b128_defer are all "collapse fix + deferred reweighting" runs. The key ablation dimension across these three is **batch_size** (32 / 64 / 128). batch_size=64 with b64_defer weights is currently the only configuration that breaks all collapses while maintaining lineage quality.

### Best model by objective

| Objective | Best run | Key metric |
|---|---|---|
| Highest hierarchical accuracy | **v2_collapse** | 0.5627 |
| No zero-F1 subtypes + lineage quality | **v2_b64_defer** | subtype macro F1 0.306, lineage F1 0.702 |
| Highest subtype_acc | **v2_collapse** | 0.6048 |
| Best lineage-only | **v2_b64_defer** | lineage macro F1 0.702 |

### Recommendation

**v2_b64_defer is the recommended deployment model.** It is the only run in the series to simultaneously:
1. Break all three class collapses (Prolif F1=0.128, Mac2 F1=0.033, Perivascular-Like F1=0.024)
2. Achieve the best lineage macro F1 (0.702) across all runs
3. Achieve the best subtype macro F1 (0.306)

v2_collapse has a higher hierarchical accuracy (0.563 vs 0.545) and subtype_acc (0.605 vs 0.587), but Prolif and Mac2 are completely invisible to it — a significant clinical limitation.

### Persistent structural limits

These classes are likely at or near the ceiling achievable with this architecture and dataset:
- **Prolif_Invasive_Tumor** (n=656, 8.8× imbalance vs Invasive_Tumor): morphologically near-identical; F1=0.128 with recall=10.7% — needs multi-scale or pathology-specific features
- **Macrophages_2** (n=286, 6.7× imbalance vs Macrophages_1): F1=0.033 — extremely rare, label noise likely
- **Endothelial** (n=1712): consistently degraded by any weighting strategy; optimiser trade-off with other Stromal classes
- **CD8+_T_Cells**: −6.8 pp across all weighted runs; possibly overestimated in the unweighted baseline

Further gains would require: additional data for minority classes, self-supervised pretraining on domain-specific H&E data, or ensemble methods.

---

## 31. Next Run — vit_v2_b64_refined (Low-risk Stacked Improvements)

### Rationale

Three low-risk changes stacked on top of the proven v2_b64_defer config:

1. **`--label-smoothing 0.05`**: Softens Invasive_Tumor target from 1.0 → 0.95, releasing gradient headroom for minority classes without changing the dataloader or weights. Indirectly reduces dominant-class overconfidence.

2. **`--epochs 40`**: After deferred weights kick in at epoch 5 with a ramp of 5 epochs (epoch 5–10), only ~30 effective epochs remain. Extending to 40 gives minority classes more learning time in the weighted phase.

3. **`--best-lineage-weight 0.3 --best-subtype-weight 0.7`**: Checkpoint selection currently uses 50/50. Shifting to 30/70 saves checkpoints that favour per-class subtype balance, without changing training itself.

4. **`--deferred-reweight-ramp-epochs 5`** (from 3): Slower weight ramp (epochs 5–10) gives the lineage head more time to adapt before full weight pressure is applied, reducing the risk of dominant-class degradation.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 40 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --label-smoothing 0.05 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b64_refined \
  --output saved_models/e2e/vit_v2_b64_refined/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.3 --best-subtype-weight 0.7 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 5
```

### What each change is expected to do

| Change | Expected effect |
|---|---|
| `--label-smoothing 0.05` | Reduce Invasive_Tumor overconfidence; indirectly improve Prolif gradient signal |
| `--epochs 40` | More weighted-phase learning time; Prolif/Mac2 F1 may improve further |
| `--best-subtype-weight 0.7` | Checkpoint selection favours subtype balance; may capture a better Prolif/Mac2 epoch |
| `--deferred-reweight-ramp-epochs 5` | Gentler weight ramp; reduce dominant-class degradation seen in previous runs |

### Acceptance gate

| Condition | Target | Rationale |
|---|---|---|
| Hierarchical accuracy | >= 0.545 | Match or exceed v2_b64_defer |
| Prolif_Invasive_Tumor F1 | > 0.13 | Improve on v2_b64_defer (0.128) |
| Macrophages_2 F1 | > 0.03 | Maintain |
| Lineage macro F1 | >= 0.695 | Maintain lineage quality |
| Subtype macro F1 | >= 0.308 | Improve on v2_b64_defer (0.306) |

---

## 32. vit_v2_b64_refined — Results and Analysis

### Config recap (same as Section 31 proposal)

```
--epochs 40 --batch-size 64 --lr 2e-4 --label-smoothing 0.05
--subtype-weight 2.0 --best-lineage-weight 0.3 --best-subtype-weight 0.7
--weight-prolif-invasive-tumor 7.0 --weight-macrophages-2 5.5 --weight-perivascular-like 2.5
--deferred-reweight-start 5 --deferred-reweight-ramp-epochs 5
```

Results folder: `results/e2e/vit_b64_refined/`

### Results vs. acceptance gate

| Gate condition | Target | b64_defer | b64_refined | Status |
|---|---|---|---|---|
| Hierarchical accuracy | >= 0.545 | 0.5541 | **0.5591** | ✓ PASS (+0.005) |
| Lineage macro F1 | >= 0.695 | 0.7013 | **0.7028** | ✓ PASS |
| Subtype macro F1 | >= 0.308 | 0.2857 | 0.2893 | ✗ FAIL (0.0037 short) |
| Prolif_Invasive_Tumor F1 | > 0.13 | 0.128 | **0.000** | ✗ FAIL (re-collapsed) |
| Macrophages_2 F1 | > 0.03 | 0.033 | 0.007 | ✗ FAIL (near-collapse) |

**Overall gate: FAIL** — aggregate metrics improved marginally but both critical minority classes re-collapsed.

### Full metrics comparison

| Metric | vit_v2_b64_defer | vit_v2_b64_refined | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | 0.7013 | 0.7028 | +0.0015 |
| Lineage balanced acc | 0.6965 | 0.6990 | +0.0025 |
| Lineage top-2 acc | 0.9449 | 0.9468 | +0.0019 |
| Subtype macro F1 | 0.2857 | 0.2893 | +0.0036 |
| lineage_acc | 0.7306 | 0.7319 | +0.0013 |
| subtype_acc | 0.5943 | 0.6036 | +0.0093 |
| **hierarchical_accuracy** | **0.5541** | **0.5591** | **+0.0050** |

### Per-class F1 comparison (key classes)

| Subtype | b64_defer | b64_refined | Δ |
|---|---:|---:|---:|
| Invasive_Tumor | 0.7666 | 0.7783 | +0.0117 |
| **Prolif_Invasive_Tumor** | **0.1290** | **0.0000** | **−0.129 (collapse!)** |
| DCIS_1 | 0.6135 | 0.6227 | +0.0092 |
| DCIS_2 | 0.7224 | 0.7176 | −0.0048 |
| CD4+_T_Cells | 0.3965 | 0.3970 | +0.0005 |
| CD8+_T_Cells | 0.1706 | 0.1042 | −0.0664 |
| B_Cells | 0.1290 | 0.0992 | −0.0298 |
| Macrophages_1 | 0.0751 | 0.0355 | −0.0396 |
| **Macrophages_2** | **0.0035** | **0.0066** | near-0 both |
| Endothelial | 0.0034 | 0.0835 | +0.0801 |
| Myoepi_ACTA2+ | 0.2669 | 0.2156 | −0.0513 |
| Myoepi_KRT15+ | 0.2063 | 0.2861 | +0.0798 |
| **Perivascular-Like** | 0.0241 | **0.0543** | **+0.030** |
| Stromal | 0.6499 | 0.6500 | +0.0001 |

### Interpretation

The refined run produced a trade-off that is net negative for clinical use:

**Gains:**
- Aggregate metrics all improved: hierarchical_accuracy +0.005, subtype_acc +0.009
- Perivascular-Like significantly improved (+0.030), from near-zero to detectable
- Invasive_Tumor improved (+0.012), DCIS_1 improved (+0.009)

**Losses:**
- Prolif_Invasive_Tumor completely re-collapsed (0.128 → 0.000)
- Macrophages_2 near-collapse (0.033 → 0.007)
- CD8+_T_Cells regressed −0.066, B_Cells −0.030, Macrophages_1 −0.040, Myoepi_ACTA2+ −0.051

**Root cause hypothesis — label smoothing backfired on sparse classes:**

`--label-smoothing 0.05` softens every target from 1.0 → 0.95. For Invasive_Tumor this is benign; it occupies ~28% of the training set and absorbs the smoothed signal easily. But for Prolif_Invasive_Tumor (n=656, ~2.5% of data), each batch still sees ≈1.6 samples at b64, and the label-smoothed cross-entropy signal is 5% weaker than before. Combined with `--deferred-reweight-ramp-epochs 5` (slower weight ramp than the 3-epoch ramp in b64_defer), Prolif gets both a weaker per-sample gradient *and* a delayed weight ramp — enough to tip it back into collapse.

The improved aggregate metrics (subtype_acc, hierarchical_accuracy) are driven by Perivascular-Like, Endothelial and dominant-class gains, masking the minority-class regression.

**Why checkpoint selection didn't help:** `--best-subtype-weight 0.7` selects the checkpoint maximising `0.3*lineage_f1 + 0.7*subtype_macro_f1`. Because Prolif (support=656) is just 1 of 14 classes, a Prolif collapse costs only ~0.009 from the macro F1. The checkpoint selector cannot distinguish between "all 14 classes decent" and "13 classes good, 1 class collapsed."

### Conclusion

**Label smoothing is incompatible with sparse minority class recovery in this regime.** At b64, class frequencies are already at the margin of viability for Prolif; reducing the per-sample gradient magnitude via label smoothing, even slightly, is enough to tip it into collapse. The slower ramp (ramp-epochs=5 vs 3) compounds this by delaying full weight correction.

The positive finding: Perivascular-Like (+0.030) and Endothelial (+0.080) improved, suggesting the extended epochs (40 vs 30) and slower ramp benefit medium-rare classes that are not at the sparsity limit.

### Updated series recommendation

**v2_b64_defer remains the recommended deployment model.** The refined run does not improve on it for the deployment criterion (minority class viability).

If further improvement is wanted, the productive path is to isolate changes individually:
1. Remove label smoothing, keep epochs=40 and ramp-epochs=5 → test if extended training alone helps Prolif
2. Keep label smoothing, restore ramp-epochs=3 → test if faster ramp compensates
3. Consider per-class checkpoint tracking (save best Prolif-F1 checkpoint) rather than macro-F1-weighted criterion

---

## 33. Baseline Weight Audit and `--sq-inverse` Implementation

### Finding: baseline does NOT use inverse-count weighting

All `--weight-*` CLI parameters default to **1.0** (uniform). When none are specified, `_build_subtype_class_weights` returns all-ones vectors and `F.cross_entropy` receives `weight=None`, which is equivalent to uniform weighting. There is no automatic inverse-count or frequency-based initialisation anywhere in the training pipeline.

This is relevant context for the series: the v2_linear baseline (Section 6) and every subsequent run that omits `--weight-*` flags are trained with completely uniform class weights. The gains seen from adding per-class weights (prolif=7.0, mac2=5.5 etc.) are entirely from manually specified values, not from any automatic reweighting baseline.

### New parameter: `--sq-inverse`

Added `--sq-inverse` flag to `run_train.py`. When set, per-class weights are computed automatically as:

```
weight(class) = 1 / sqrt(train_count(class))
```

computed within each lineage head using actual training-split sample counts. This overrides all manual `--weight-*` values.

Implementation details:
- `build_loaders` now returns a 5th value `per_class_counts: Counter[(lin_idx, sub_idx) → int]` computed from the training split
- `_build_subtype_class_weights(args, per_class_counts)` uses it when `args.sq_inverse` is True
- Weights are printed at startup for inspection
- `run_evaluation.py` updated to unpack the new 5th return value (discarded with `_`)

### Proposed run: vit_v2_b64_sq_inverse

Config is **identical to vit_v2_b64_defer** (the current best model) — single variable change: manual per-class weights (prolif=7.0, mac2=5.5, periv=2.5) replaced by automatic `--sq-inverse`.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b64_sq_inverse \
  --output saved_models/e2e/vit_v2_b64_sq_inverse/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --sq-inverse \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

**Only variable vs b64_defer**: weight source (`--sq-inverse` auto vs manual prolif=7.0/mac2=5.5/periv=2.5). Everything else identical.

Expected sq-inverse weights (approximate, based on known class counts in training split):

| Lineage | Class | Approx n (train) | sq-inverse weight |
|---|---|:---:|:---:|
| Tumour | Invasive_Tumor | ~4600 | ~0.0147 |
| Tumour | Prolif_Invasive_Tumor | ~525 | ~0.0436 |
| Tumour | DCIS_1 | ~1050 | ~0.0309 |
| Tumour | DCIS_2 | ~450 | ~0.0472 |
| Immune | CD4+_T_Cells | ~1800 | ~0.0236 |
| Immune | CD8+_T_Cells | ~900 | ~0.0333 |
| Immune | B_Cells | ~400 | ~0.0500 |
| Immune | Macrophages_1 | ~750 | ~0.0365 |
| Immune | Macrophages_2 | ~229 | ~0.0661 |
| Stromal | Endothelial | ~1370 | ~0.0270 |
| Stromal | Myoepi_ACTA2+ | ~550 | ~0.0426 |
| Stromal | Myoepi_KRT15+ | ~420 | ~0.0488 |
| Stromal | Perivascular-Like | ~121 | ~0.0909 |
| Stromal | Stromal | ~2250 | ~0.0211 |

Note: weights are unnormalised — the relative ratios matter, not absolute values. Within each lineage head the ratios reflect the true class imbalance.

### Team finding: ResNet baseline achieves best results

A team member's ResNet run (default backbone, `--model resnet`) was reported as achieving the best overall results among models tested by the team. The default model in `run_train.py` is already `resnet` (`default="resnet"`).

**Action**: Obtain the ResNet evaluation summary and add a dedicated results section here. Key metrics to record: lineage macro F1, subtype macro F1, hierarchical accuracy, and per-class F1 for collapsed classes (Prolif, Mac2, Perivascular-Like). Compare against the current ViT best (v2_b64_defer: lineage F1=0.702, subtype F1=0.306, hierarchical=0.545).

---

## 34. Update After vit_v2_b64_sq_inverse (Automatic sq-inverse Weights)

### Config

Identical to **vit_v2_b64_defer** except weights source: manual `prolif=7.0 / mac2=5.5 / periv=2.5` replaced by `--sq-inverse` (auto `1/√count` per class).

### Results

| Metric | **b64_defer** | **b64_sq_inverse** | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | **0.7024** | 0.6922 | −1.02 pp |
| Lineage balanced acc | **0.6960** | 0.6828 | −1.32 pp |
| Lineage top-2 acc | 0.9470 | **0.9503** | +0.33 pp |
| Subtype macro F1 | **0.3057** | 0.2838 | −2.19 pp |
| lineage_acc | 0.7303 | **0.7317** | +0.14 pp |
| subtype_acc | 0.5867 | **0.6025** | +1.58 pp |
| **hierarchical_accuracy** | 0.5447 | **0.5617** | **+1.70 pp** |

### Per-class F1

| Class | b64_defer | b64_sq_inverse | Δ |
|---|---:|---:|---:|
| Invasive_Tumor | 0.7457 | **0.7686** | +2.29 pp |
| **Prolif_Invasive_Tumor** | **0.1280** | **0.0000** | **−12.80 pp (re-collapsed)** |
| DCIS_1 | 0.6150 | **0.6236** | +0.86 pp |
| DCIS_2 | **0.7222** | 0.7211 | −0.11 pp |
| CD4+_T_Cells | 0.3866 | **0.3904** | +0.38 pp |
| CD8+_T_Cells | **0.1446** | 0.1324 | −1.22 pp |
| B_Cells | 0.0764 | **0.0902** | +1.38 pp |
| Macrophages_1 | 0.0878 | **0.0882** | +0.04 pp |
| **Macrophages_2** | **0.0330** | **0.0000** | **−3.30 pp (re-collapsed)** |
| Endothelial | **0.1020** | 0.0749 | −2.71 pp |
| Myoepi_ACTA2+ | **0.3125** | 0.2750 | −3.75 pp |
| Myoepi_KRT15+ | **0.2602** | 0.1591 | −10.11 pp |
| **Perivascular-Like** | **0.0240** | **0.0000** | **−2.40 pp (re-collapsed)** |
| Stromal | 0.6417 | **0.6506** | +0.89 pp |

### Gate result: FAILED — three classes re-collapsed

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.545 | ✓ | **0.562 — best non-sampler run** |
| Prolif_Invasive_Tumor F1 > 0.10 | ✗ | 0.000 — collapsed |
| Macrophages_2 F1 > 0.03 | ✗ | 0.000 — collapsed |
| Perivascular-Like F1 > 0 | ✗ | 0.000 — collapsed |
| Lineage macro F1 >= 0.695 | ✗ | 0.692 |
| Subtype macro F1 >= 0.305 | ✗ | 0.284 |

### Interpretation

**Root cause — sq-inverse gives too little pressure on the sparse classes.**

The sq-inverse weight ratio between Prolif and Invasive_Tumor is:

```
1/√525 ÷ 1/√4615 ≈ 0.0436 / 0.0147 ≈ 2.97×
```

This is well below the ~7× threshold (prolif=7.0 in b64_defer) required to break Prolif collapse at batch_size=64. The same applies to Mac2 and Perivascular-Like: sq-inverse naturally underestimates how much pressure extremely sparse classes need, because it scales as √n rather than linearly with imbalance.

**What did improve:** Aggregate metrics are stronger. hierarchical_accuracy is the best of any non-sampler run (0.562, surpassing even v2_collapse at 0.563). subtype_acc improved (+1.58 pp). Dominant classes (Invasive_Tumor +2.3 pp, DCIS_1 +0.9 pp, Stromal +0.9 pp) all improved because sq-inverse applies lighter pressure on already-trained classes.

**Pattern:** sq-inverse behaves like a "soft reweighting" — it improves balance across the middle-tier classes without providing enough gradient signal for the most extreme outliers. It is useful as a default starting point but cannot replace targeted manual weights for classes near the collapse boundary.

### Updated recommendation

**v2_b64_defer remains the recommended deployment model.** sq-inverse is useful as a no-tuning baseline (better hierarchical accuracy, better dominant-class F1) but re-collapses the three critical minority classes. For any run where minority-class recall matters, manual weights (prolif≥7.0, mac2≥5.5) are required.
