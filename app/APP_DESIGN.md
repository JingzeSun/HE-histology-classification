# DATA3888-image-13 — App Design

> v1.0

---

## 1. Stack

Streamlit.

---

## 2. User Stories

**1. DATA3888 reviewer / lecturer**
As a reviewer or lecturer,
I want to grasp the project's output, highlights, and value within 30 seconds,
so I can judge it quickly without reading command-line dumps or training logs.

**2. Researcher with a biology background**
As a biology researcher,
I want to upload one or many cell images and immediately see the predictions, CAM saliency regions, and per-class confidence,
so I can understand the model's behavior and reliability without reading code or logs.

**3. Developer / tuner**
As a model developer,
I want to compare baseline vs stagewise across backbones in one place and see which classes the model gets wrong,
so I can iterate faster instead of jumping between directories, scripts, and PNG files.

**4. Demo / poster session**
As a student presenting the project,
I want to generate a clean, interpretable, CAM-annotated figure with a few clicks,
so I can highlight the model's interpretability live.

---

## 3. Features

#### F0. Project intro
- Architecture diagram

#### F1. Single Cell Inference
- Upload one cell image
- Pick backbone (ResNet / ViT / MobileNet) and pipeline (flat / e2e / stagewise)
- Output:
  - Predicted lineage (3 classes) + probability bar chart
  - Predicted subtype (14 global classes) + probability bar chart
  - Top-3 candidates + confidence
  - Red warning when confidence falls below an ECE-calibrated threshold

#### F2. CAM Visualization (Score-CAM)
- Show original image and Score-CAM overlay side by side, on top of F1
- Lets the user see what the model is looking at

#### F3. Batch Inference
- Upload a zip / folder, or pick a built-in val subset
- Run all images, export CSV (filename, pred_lineage, pred_subtype, conf, ...)
- Live progress bar

#### F4. Model Comparison Dashboard
- Pick two runs (e.g. `eval_vit` vs `stagewise_eval_vit`), show side by side:
  - Three tables: lineage / subtype macro-F1, balanced acc, hierarchical acc
  - Confusion matrices side by side (`st.image` two-column)
  - Per-lineage subtype breakdown
- Add Δ column (stagewise − baseline) and a winner tag

#### F5. Dataset Browser
- Browse samples from each class under `Data/` (9 thumbnails per class)
- Class distribution bar chart, colored by lineage
- Sample counts per train/val/test split

#### F6. "Why was the model wrong?" — Misclassification analysis
- Load val-set predictions
- Filters: true_class, pred_class, confidence range
- Show top-N misclassified images + CAM + true-vs-predicted probabilities
- Evidence for reviewers that the team did real diagnostic work

#### F7. PCA / HOG feature visualization
- Reuse output from `pca/pca_evaluation.py`
- Interactive 2D scatter (`plotly`), hover to preview thumbnails
- Makes it visible which classes overlap in feature space (e.g. why macrophage_2 is hard)

#### F8. Active Learning / Uncertainty Triage
- Run val, sort by prediction entropy (high to low)
- List top-50 most uncertain samples
- "If you have a labeling budget, start here"

#### F9. Training History Replay
- Read `training_history.json` / `training_curves.png`
- Interactive loss / acc / F1 curves (`plotly`)
- Overlay multiple runs

#### F10. Foundation Model toggle
- Add UNI / Phikon options on top of F1 (`foundation_loader.py` already exists)
- Compare a generic backbone vs a pathology foundation model on the same image

#### F11. Spatial context visualization
- For samples with coordinates from `cbr.csv`, show the cell's location on the slide and its neighbors
- Reuse the 5-dim neighborhood features from `spatial_features.py`
- Many Stromal vs Immune mistakes come from spatial context — show it

#### F12. Aux head fusion toggle (demo)
- A switch for `_fuse_lineage_with_aux`
- Let users see live how the fusion threshold shifts the Imm↔Str boundary
- Good for teaching

#### F13. Report export (PDF / Markdown)
- Pick a config → generate a one-page shareable report (model card + key metrics + CAM examples)
- `streamlit-pdf` or `weasyprint`

---

## 4. Information Architecture

```

Sidebar (global)
  Run:        [eval_vit / eval_resnet / stagewise_eval_vit]
  Backbone:   [ResNet / ViT / MobileNet / Foundation]
  Pipeline:   [Baseline / Stagewise]
  Aux Fusion: [On/Off + threshold slider]
  Spatial:    [On/Off]

Tab 1: Overview      → F0 intro, data overview, best-model card
Tab 2: Single Image  → F1 + F2 (inference + CAM)
Tab 3: Batch         → F3 (batch inference + export)
Tab 4: Compare       → F4 (baseline vs stagewise)
Tab 5: Diagnose      → F6 + F8 (errors + uncertainty)
Tab 6: Explore       → F5 + F7 + F9 (data / features / curves)

```

---

## 5. Project Layout (new `app/` directory)

```
DATA3888-image-13/
├── pipeline/
├── app/                          # new
│   ├── streamlit_app.py          # entry point
│   ├── pages/
│   │   ├── Single_Image.py
│   │   ├── Batch.py
│   │   ├── Compare.py
│   │   ├── Diagnose.py
│   │   └── Explore.py
│   ├── core/                     # app-only helpers
│   │   ├── model_loader.py       # cached model loading
│   │   ├── inference.py          # unified flat/e2e/stagewise interface
│   │   ├── cam_helper.py         # ScoreCAM → PIL
│   │   └── results_loader.py     # parse evaluation_summary.txt
│   └── assets/
│       ├── demo_images/
│       └── style.css
└── ...
```
