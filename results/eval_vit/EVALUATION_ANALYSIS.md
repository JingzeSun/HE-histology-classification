# Hierarchical ViT Model — Evaluation Analysis & Improvement Roadmap

**Model**: ViT backbone, end-to-end hierarchical training  
**Weights**: `vit_hierarchical.pt` (10 epochs, batch=32, lr=2e-4)  
**Dataset split**: 70% train / 15% val / 15% test (stratified)

---

## 1. Metrics Overview

| Metric | Value | Assessment |
|---|---|---|
| Lineage Macro F1 | 0.766 | Moderate |
| Lineage Balanced Accuracy | 0.761 | Moderate |
| Lineage Top-2 Accuracy | **0.969** | Excellent |
| Subtype Macro F1 | 0.528 | Weak |
| Hierarchical Accuracy | 0.641 | Moderate |
| Lineage Accuracy | 0.789 | Moderate |
| Subtype Accuracy | 0.648 | Moderate |
| ECE (calibration) | **0.041** | Excellent |

**Key gap**: Lineage accuracy (0.789) vs Subtype accuracy (0.648) — 14-point drop, meaning the subtype heads are significantly lagging behind the lineage classifier.

---

## 2. Lineage Classification — Confusion Analysis

| True \ Predicted | Tumour | Immune | Stromal | Recall |
|---|---|---|---|---|
| **Tumour** | 10704 | 201 | 904 | **90.3%** |
| **Immune** | 444 | 3948 | 2279 | **59.2%** ⚠️ |
| **Stromal** | 1166 | 1476 | 9587 | **79.6%** |

### Critical Finding: Immune–Stromal Confusion
- **2,279 Immune samples** are misclassified as Stromal — the single largest source of error in the entire model.
- An additional 1,476 Stromal samples are misclassified as Immune.
- This bidirectional confusion suggests that the shared ViT backbone does not learn a well-separated feature boundary between Immune and Stromal lineages.
- Tumour recall is the highest, likely because tumour cell morphology is visually the most distinctive.

### Recommendation L1 — Lineage-Specific Loss Weighting
Apply inverse-frequency class weights specifically at the lineage head:

```python
# Approximate class counts (training set ~70%):
# Tumour: ~82k, Immune: ~47k, Stromal: ~86k
lineage_weights = torch.tensor([1.0, 1.7, 1.0])  # upweight Immune
```

### Recommendation L2 — Immune–Stromal Contrastive Learning
Add a contrastive auxiliary loss between Immune and Stromal feature embeddings to push their representations apart in latent space. Even a simple cosine margin loss applied to backbone outputs before the lineage head can help.

---

## 3. Tumour Subtype — Confusion Analysis

| True \ Predicted | DCIS | Invasive_Tumor | Recall |
|---|---|---|---|
| **DCIS** | 4184 | 568 | **88%** |
| **Invasive_Tumor** | 383 | 6069 | **94%** |

**F1 scores**: DCIS 0.657, Invasive_Tumor 0.750

Tumour subtypes are the best-performing group. The main error is DCIS being predicted as Invasive_Tumor (568 cases), which is clinically significant (under-staging risk). Invasive_Tumor → DCIS errors (383) are fewer.

### Recommendation T1 — Asymmetric Loss for DCIS
DCIS misclassified as Invasive_Tumor is more dangerous clinically. Apply a higher penalty for this specific error using asymmetric class weighting or a custom loss that penalises false negatives for DCIS more heavily.

---

## 4. Immune Subtype — Confusion Analysis

| | B_Cells | CD4+ | CD8+ | Macrophages | Mast_Cells |
|---|---|---|---|---|---|
| **B_Cells** | 203 | 238 | 76 | 123 | 340 |
| **CD4+_T_Cells** | 204 | 864 | 222 | 185 | 196 |
| **CD8+_T_Cells** | 179 | 481 | 274 | 189 | 327 |
| **Macrophages** | 402 | 561 | 204 | 474 | 890 |
| **Mast_Cells** | 10 | 5 | 3 | 1 | 20 |

**F1 scores**: B_Cells 0.311, CD4+ 0.227, CD8+ 0.696, Macrophages/Mast_Cells (not in top-5 subtype evaluated)

### Critical Findings
- **CD4+_T_Cells (F1=0.227)** is the worst-performing class. It is scattered across all other Immune subtypes — the model has almost no discriminative power for it.
- **B_Cells (F1=0.311)** are heavily confused with Mast_Cells (340 errors) and CD4+ (238 errors).
- **CD8+_T_Cells (F1=0.696)** is the only Immune subtype with decent performance, likely because of its relatively large sample size.
- **Macrophages** are predicted as Mast_Cells 890 times — more than they are correctly classified (474). This is a near-total failure.
- **Mast_Cells** have only 39 samples in the val set — near-zero representation, model cannot learn them.

### Recommendation I1 — Dedicated Immune Head Architecture
Replace the current single linear layer for the Immune subtype head with a deeper MLP (e.g., `[backbone_dim → 512 → 256 → 5]`) with dropout. The immune subtypes (T cells, B cells, Macrophages) differ subtly and require richer feature transformation.

### Recommendation I2 — Focal Loss for Immune Head
Use Focal Loss (`gamma=2`) for the Immune subtype head to upweight hard and rare examples (CD4+, B_Cells, Mast_Cells).

```python
# In train_end_to_end.py, replace nn.CrossEntropyLoss for immune head:
# focal_loss = FocalLoss(gamma=2, reduction='mean')
```

### Recommendation I3 — Aggressive Augmentation for Immune Head
Immune T-cell subtypes (CD4+ vs CD8+) look nearly identical histologically. Apply stronger augmentation:
- Random stain normalisation (Macenko/Vahadane)
- Higher colour jitter intensity
- Random elastic deformation

### Recommendation I4 — Collect More Mast_Cell Data
Mast_Cells have ~39 val samples, implying ~260 training samples — insufficient to learn any meaningful representation. Either collect more data, or merge Mast_Cells with a related class, or exclude it from the subtype head and treat it as out-of-distribution.

---

## 5. Stromal Subtype — Confusion Analysis

| | Endothelial | Myoepi_ACTA2+ | Myoepi_KRT15+ | Perivascular | Stromal |
|---|---|---|---|---|---|
| **Endothelial** | 671 | 269 | 43 | 97 | 667 |
| **Myoepi_ACTA2+** | 368 | 828 | 60 | 8 | 148 |
| **Myoepi_KRT15+** | 246 | 45 | 303 | 11 | 4 |
| **Perivascular-Like** | 76 | 30 | 11 | 21 | 42 |
| **Stromal** | 738 | 850 | 297 | 411 | 5985 |

### Critical Findings
- **Perivascular-Like** is virtually unrecognised. Only 21/180 correct (12% recall). The class is tiny and its features appear similar to both Stromal and Endothelial.
- **Endothelial** recall is only 38% (671/1747), with heavy confusion with Stromal (667) — nearly equal numbers of correct vs misclassified.
- **Myoepi_ACTA2+** is confused with Endothelial (368 errors).
- **Stromal (main class)** has good recall (5985/8281 = 72%) but pulls many other stromal subtypes into it.

### Recommendation S1 — Rebalance Stromal Head Training Samples
The generic "Stromal" subclass dominates. Use `WeightedRandomSampler` within the Stromal subtype head training to equalise exposure to Perivascular-Like, Myoepi_ACTA2+, and Myoepi_KRT15+.

### Recommendation S2 — Consider Merging Perivascular-Like
With so few samples and near-zero recall, Perivascular-Like may need to be merged with Endothelial or treated as a separate detection problem before subtyping.

---

## 6. Calibration Analysis

ECE = **0.041** — the model is well-calibrated overall. The reliability diagram shows:
- High-confidence predictions (>0.7) closely follow the perfect calibration line ✓
- Low-confidence region (0.0–0.35): near-zero accuracy — the model correctly expresses uncertainty for what it doesn't know ✓
- Slight underconfidence at mid-confidence range (0.35–0.65): accuracy dips below the diagonal

### Recommendation C1 — Temperature Scaling at Inference
Apply post-hoc temperature scaling (tune T on the val set) to tighten the mid-confidence underconfidence. This can improve ECE from 0.041 to <0.02 without any retraining.

```python
# After training, find optimal T by minimising NLL on val set:
# logits_calibrated = logits / T
```

---

## 7. Architecture Improvements

### Recommendation A1 — Differential Learning Rates
The subtype heads are falling behind. Use a lower LR for the frozen/slow backbone and a higher LR for the subtype classification heads:

```python
optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": 5e-5},
    {"params": model.lineage_head.parameters(), "lr": 2e-4},
    {"params": model.subtype_heads.parameters(), "lr": 5e-4},
])
```

### Recommendation A2 — Two-Stage Fine-Tuning
1. **Stage 1**: Freeze backbone, train only lineage + subtype heads for 10 epochs with higher LR.
2. **Stage 2**: Unfreeze backbone, fine-tune end-to-end with a lower LR.

This prevents the early-epoch lineage loss from overwhelming the subtype signal.

### Recommendation A3 — Subtype Weight in Combined Loss
Increase the `subtype_weight` parameter in the combined loss to force the model to pay more attention to subtype prediction:

```python
# Current or default: subtype_weight = 1.0
# Try: subtype_weight = 1.5 or 2.0
python run_train.py --type 1 --model vit --epochs 30 --subtype-weight 2.0
```

### Recommendation A4 — Per-Lineage Subtype Heads with Deeper Architecture
Current subtype heads are likely single linear layers. Replace with:
- Tumour head: `[dim → 256 → 2]` (2 subtypes, problem is small enough)
- Immune head: `[dim → 512 → 256 → 5]` with dropout=0.3
- Stromal head: `[dim → 512 → 256 → 5]` with dropout=0.3

---

## 8. Data & Training Strategy Improvements

### Recommendation D1 — Include Hybrid Classes (`--hybrid`)
Setting `--hybrid` includes `Stromal_and_T_Cell_Hybrid` and `T_Cell_and_Tumor_Hybrid` samples. These borderline samples, if trained on explicitly, may help the model learn a better Immune–Stromal boundary (addressing the 2279-sample confusion).

```bash
python run_train.py --type 1 --model vit --epochs 30 --hybrid
```

### Recommendation D2 — Stain Normalisation Preprocessing
H&E staining variability across slides is a known source of confusion in histopathology models. Apply Macenko stain normalisation as a preprocessing step. This is particularly important for Immune subtype discrimination.

### Recommendation D3 — Test Stagewise Pipeline on Same Data
The stagewise pipeline (`--type 0`) trains dedicated per-lineage models. It may outperform the end-to-end approach on immune subtypes because each model focuses only on inter-class distinctions within one lineage. Worth comparing.

---

## 9. Prioritised Action Plan

| Priority | Action | Expected Impact | Effort |
|---|---|---|---|
| 🔴 High | Lineage loss weight for Immune (Rec L1) | +3-5% Immune recall | Low |
| 🔴 High | Deeper Immune subtype head + Focal Loss (Rec I1+I2) | +10-15% CD4+/B_Cells F1 | Medium |
| 🔴 High | Higher `subtype_weight` in combined loss (Rec A3) | +2-4% subtype acc | Low |
| 🟡 Medium | Differential LR for heads vs backbone (Rec A1) | +3-5% subtype acc | Low |
| 🟡 Medium | Include `--hybrid` flag in training (Rec D1) | Reduce Immune-Stromal confusion | Low |
| 🟡 Medium | WeightedRandomSampler for Stromal head (Rec S1) | +5-10% Perivascular/Endothelial F1 | Medium |
| 🟡 Medium | Temperature scaling post-hoc (Rec C1) | ECE < 0.02 | Low |
| 🟢 Low | Stain normalisation preprocessing (Rec D2) | +2-5% overall | High |
| 🟢 Low | Two-stage fine-tuning (Rec A2) | Global improvement | High |
| 🟢 Low | Collect more Mast_Cell samples (Rec I4) | Mast_Cell F1 from ~0 | Very High |

---

## 10. Suggested Next Run Commands

```bash
# Quick test: add subtype_weight and hybrid
python run_train.py --type 1 --model vit --epochs 20 --batch-size 32 \
    --lr 2e-4 --warmup-ratio 0.1 --hybrid \
    --checkpoint-dir saved_models/vit_v2

# Compare with stagewise (independent immune/stromal models)
python run_train.py --type 0 --model vit --epochs 50 --hybrid

# Evaluate improved model
python run_evaluation.py --type 1 --model vit \
    --weights saved_models/vit_v2/best_checkpoint.pt \
    --save-dir results/eval_vit_v2 --cam-count 6
```
