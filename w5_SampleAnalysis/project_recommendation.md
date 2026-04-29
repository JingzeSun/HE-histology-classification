# Week 5 Project Direction Recommendations
### DATA3888 Stream 4 — Biotechnology Image Analysis

---

## Background: What the Data Tells Us

Based on the exploratory analysis of the B Cell H&E image dataset:

1. **CNN features are meaningfully structured** — ResNet18 explains ~80% of variance in 20 PCA dimensions, far better than raw pixels
2. **Stain intensity is the dominant technical signal** — any model must be robust to this
3. **B cells show continuous within-class variation** — the full multi-class problem is genuine and non-trivial
4. **Dataset size (~5000 per class) is appropriate** for transfer learning approaches

*Key visualisations from EDA:*

![Sample B Cells — H&E Stained](visualizations/01_sample_grid.png)

![t-SNE of CNN Features — Continuous Within-Class Distribution](visualizations/14_tsne_cnn.png)

![CNN PCA Scatter — Compact Feature Structure](visualizations/11_pca_scatter_cnn.png)

---

## Week 5 Task: Project Idea Framing

For each idea, consider: **Audience · Characteristics · Impact · Scope · Feasibility**

---

## Recommended Direction 1 — Interpretable CNN Cell Classifier

### Core Idea
Build a CNN-based classifier (using transfer learning on ResNet18/ResNet50) to identify cell types (cluster IDs) from H&E images, with **visual interpretability** as the core deliverable.

### Audience
- **Primary**: Histopathologists and clinical researchers who need to validate automated cell identification
- **Secondary**: Bioinformaticians working on spatial transcriptomics pipelines
- **Characteristics**: Domain experts who are sceptical of "black box" models; they need to understand *why* a prediction was made before they trust it for clinical use

### Impact
- Reduces manual counting and annotation time significantly
- Interpretability tools (Grad-CAM, SHAP) show *which morphological features* drive the prediction — this bridges the gap between CV and pathology domain knowledge
- Directly addresses the project's "examine interpretability" challenge

### Scope
| Component | Description |
|---|---|
| Data pipeline | Load all cell type folders, standardise sizes, split train/val/test |
| Model | Fine-tune ResNet18 or EfficientNet-B0 on multi-class cell labels |
| Interpretability | Grad-CAM heatmaps overlaid on cell images per predicted class |
| Interactive tool | Streamlit app: upload image → show predicted cell type + Grad-CAM overlay |
| Evaluation | Accuracy, confusion matrix, per-class F1 |

### Feasibility
- ✅ RTX 4070 GPU available — fine-tuning ~5000 images/class will complete in minutes
- ✅ Pre-trained ResNet18 already tested and working in this environment
- ✅ Streamlit is simple to deploy locally
- ⚠️ Need to download and load the full multi-class dataset (other cell type folders)
- ⚠️ Class imbalance across cell types may require weighting strategies

---

## Recommended Direction 2 — Training Data Impact Assessment

### Core Idea
Systematically assess how the **composition and size of training data** affects cell classification performance. For example: what happens if we train on 10%, 25%, 50%, 100% of data? What if certain cell types are underrepresented?

### Audience
- **Primary**: Computational biologists and data scientists designing cell annotation pipelines
- **Secondary**: Lab researchers deciding how much labelling effort to invest
- **Characteristics**: Quantitative audience, comfortable with plots and tables; they want to know the practical minimum data needed for reliable classification

### Impact
- Provides **data efficiency guidelines** directly applicable to future dataset collection
- Reveals whether the current ~5000 images per class is sufficient or if more data would substantially improve performance
- Directly addresses the project's "assess impact of training data" challenge

### Scope
| Component | Description |
|---|---|
| Learning curves | Train with varying fraction of labelled data (10%→100%), plot accuracy vs. data size |
| Class drop experiments | Remove one class at a time and measure confusion / misclassification patterns |
| Augmentation study | Compare performance with/without standard augmentation (flip, rotate, colour jitter) |
| Interactive tool | Streamlit app with sliders: choose training %, see predicted accuracy curve |

### Feasibility
- ✅ Straightforward to implement with sklearn/PyTorch
- ✅ GPU makes repeated training experiments fast
- ✅ Well-defined metrics and clean experimental design
- ⚠️ Requires the full multi-class dataset
- ⚠️ Many training runs needed — parallelise or use pre-extracted CNN features as input (fast)

---

## Comparison Summary

| Criterion | Direction 1 (Interpretable Classifier) | Direction 2 (Training Data Impact) |
|---|---|---|
| **Audience** | Pathologists, clinicians | Data scientists, lab researchers |
| **Novelty** | Medium–High (Grad-CAM on H&E) | Medium (well-studied but applied to this dataset) |
| **Technical depth** | CNN fine-tuning + XAI | Systematic experiment design |
| **Visual deliverable** | Grad-CAM overlays, confusion matrix | Learning curves, heatmaps |
| **Scope risk** | Low–Medium | Low |
| **Feasibility** | High | High |
| **Interdisciplinary** | Strong (bio + CV + XAI) | Strong (bio + stats + CV) |

---

## Recommended Primary Direction: Direction 1

Direction 1 best satisfies all five Week 5 criteria:

| Criterion | Answer |
|---|---|
| **Audience** | Histopathologists and clinical researchers needing trustworthy automated cell identification |
| **Characteristics** | Domain experts who understand morphology but not deep learning; need visual explanations |
| **Impact** | Reduces annotation burden; interpretability makes the tool clinically trustworthy |
| **Scope** | Multi-class CNN classifier + Grad-CAM + Streamlit demo |
| **Feasibility** | High — ResNet18 already running on local GPU; ~1 week to MVP |

Direction 2 can serve as a **secondary experiment** within the same project (training data ablation is a natural extension once the classifier is built).

---

## Immediate Next Steps

1. **Download the full multi-class dataset** (other cell type folders from the OneDrive link)
2. **Run `sample.py` on each cell type folder** to compare PCA/t-SNE distributions across classes
3. **Set up the training pipeline**: data loader → ResNet18 fine-tune → evaluate
4. **Test one Grad-CAM visualisation** on a correctly classified B cell to validate interpretability

---

*Based on preliminary EDA results in `visualizations/` · Week of 2026-03-26*
