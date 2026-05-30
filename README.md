# DATA3888 — Image Group 13

**Is a biologically informed hierarchical pipeline more suitable than a flat classifier for H&E breast cancer cell image classification?**

This repository contains the full code for the DATA3888 interdisciplinary
project: end-to-end and stagewise hierarchical H&E cell classifiers, a
flat 13-class baseline, a 12-marker IHC-style gene baseline, the PCA /
silhouette feature-separability analyses, and an interactive **Streamlit**
demo app that wraps every deployed checkpoint behind a single UI.

- 🌐 **Code repo:** <https://github.sydney.edu.au/jsun0632/DATA3888-image-13>
- 🤗 **Model checkpoints (Hugging Face):** <https://huggingface.co/Jsun0632/data3888-image-13>

> **Reproduction notebook.** [`reproduce.ipynb`](reproduce.ipynb) runs the
> steps documented below in order — optional training of the end-to-end
> Phikon model, checkpoint retrieval from Hugging Face, evaluation,
> regeneration of the report figures, and the Streamlit application. The
> figure stage reproduces from the committed result files and requires
> neither `Data/` nor the checkpoints. Open the notebook from the
> repository root and run the cells in order.

---

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [What's NOT in the repo](#2-whats-not-in-the-repo) — Data, checkpoints, foundation backbones
3. [Setup & dependencies](#3-setup--dependencies)
4. [Training pipelines](#4-training-pipelines)
5. [Evaluation](#5-evaluation)
6. [Running the Streamlit app](#6-running-the-streamlit-app)
7. [Reproducing report figures](#7-reproducing-report-figures)

---

## 1. Repository layout

```
DATA3888-image-13/
├── app/                            Streamlit app (the deployed UI)
│   ├── streamlit_app.py            Entry point — run via streamlit
│   ├── pages/                      Multipage UI (Single Image / Batch / Compare / …)
│   ├── core/                       Model registry, inference, caching, sidebar
│   ├── assets/demo_images/         60 pre-bundled crops, 3 per class
│   ├── requirements-app.txt        App-only Python deps
│   └── README.md                   App-specific notes
│
├── pipeline/                       All training code lives here
│   ├── e2e/                        End-to-end hierarchical (Phikon / Virchow2 / ViT / ResNet)
│   │   ├── run_train.py            python pipeline/e2e/run_train.py …
│   │   └── run_evaluation.py       python pipeline/e2e/run_evaluation.py …
│   ├── stagewise/                  Stagewise: L1 lineage + 3 L2 subtype heads (ResNet18)
│   │   ├── split.py                Build leakage-safe train/val/test CSVs
│   │   ├── train.py                python -m pipeline.stagewise.train …
│   │   └── e2e_test.py             python -m pipeline.stagewise.e2e_test …
│   ├── flat/                       Flat 13-class baseline (ViT / ResNet)
│   ├── fix/                        Rare-class "fix" models (Plan A — Prolif rescue)
│   ├── gene_baseline/              12-marker IHC-style MLP — modality ceiling
│   ├── baseline/                   Legacy single-script E2E (kept for repro)
│   ├── cellgraph/                  Cell-graph experiments (exploratory)
│   └── lib/                        Shared: config, data loaders, losses, eval, CAMs
│
├── pca/                            PCA / t-SNE / UMAP feature-separability analyses
├── scripts/                        Cross-pipeline tools (compare_pipelines, cross_model_agreement, …)
├── results/                        Evaluation outputs: metrics, confusion matrices, CAMs
├── archive/                        Legacy / week-5 scripts kept for provenance
│
├── requirements.txt                Core Python deps (torch installed by install.sh)
├── install.sh                      Bash setup: PyTorch CUDA 12.8 + requirements
└── README.md                       This file
```

---

## 2. What's NOT in the repo

These directories are deliberately **gitignored** because they are too
large, are proprietary data, or are reproducible from the checkpoints on
Hugging Face. **You will need to obtain them separately before running
training or the app.**

| Directory | Required for | How to obtain |
|---|---|---|
| `Data/` | Training, evaluation, app (canned demos use bundled crops) | Course-curated single-cell H&E crops distributed by the DATA3888 2025 unit coordinators on OneDrive (`Shila Ghazanfar / DATA3888_2025 / Image_Data / 100`). Not redistributed publicly — request access via course staff. The crops are pre-segmented and grouped by cell type; underlying tissue is from a 10x Genomics Xenium breast-cancer reference (Pal et al., 2021) but the segmentation, class labels and curation are course-internal, so do **not** try to substitute a freshly downloaded Xenium bundle. |
| `saved_models/` | Evaluation, app | Pull the deployed checkpoints from Hugging Face — see [§2.2](#22-checkpoints--from-hugging-face). The app's `model_loader.resolve_ckpt` will auto-pull on first launch. |
| `pretrained/virchow2/` | E2E Virchow2 training / inference (optional) | Mirror `paige-ai/Virchow2` from Hugging Face. **Gated:** you must accept the license at <https://huggingface.co/paige-ai/Virchow2> and authenticate with `huggingface-cli login`. |

### 2.1 Expected `Data/` layout

The course-distributed bundle decompresses straight into this shape:

```
Data/
├── B_Cells/              one PNG per cell crop (folder name = ground-truth label)
├── CD4+_T_Cells/         merged with CD8+_T_Cells into a single T_Cells class at training time
├── CD8+_T_Cells/
├── DCIS_1/               DCIS_2/
├── Endothelial/
├── Invasive_Tumor/       Prolif_Invasive_Tumor/   (some older scripts spell it "Prolif…")
├── Macrophages_1/        Macrophages_2/
├── Myoepi_ACTA2+/        Myoepi_KRT15+/
├── Perivascular-Like/    Stromal/
├── IRF7+_DCs/            LAMP3+_DCs/   Mast_Cells/   (rare classes — excluded by default)
├── Stromal_and_T_Cell_Hybrid/   T_Cell_and_Tumor_Hybrid/   (hybrids — excluded)
├── Unlabeled/            (excluded)
├── xenium_rep1/          GSM7780153_Post-Xenium_HE_Rep1.ome.tif (raw whole-slide, used only by exploratory tools)
└── metadata_code/
    ├── cbr.csv                 Cell-by-region table: coords, area, marker counts. REQUIRED for the leakage-safe spatial split AND for the 5-dim spatial features.
    ├── cell_boundaries.csv
    └── 41467_2023_43458_MOESM4_ESM.xlsx
```

The image-classification pipelines (`pipeline/e2e`, `pipeline/stagewise`,
`pipeline/flat`) read **only** the PNG crops under `Data/<cell-type>/`
plus `Data/metadata_code/cbr.csv`. The `xenium_rep1/` raw slide is
optional — only used by archive / exploration scripts.

### 2.2 Checkpoints — from Hugging Face

The full deployment set is mirrored at
<https://huggingface.co/Jsun0632/data3888-image-13>:

| Folder in HF repo | Local path used by `app/core/registry.py` | What it is | Test hier-acc | Notes |
|---|---|---|---:|---|
| `phikon_v7_full_ema/best_checkpoint.pt` | `saved_models/phikon_v7_full_ema/` | E2E · Phikon ViT-B + EMA + 5-dim spatial · soft routing · flat-blend 0.4 | **0.611** | Deployment SOTA — best calibration (ECE 0.005) |
| `virchow2_v9/best_checkpoint.pt` | `saved_models/virchow2_v9/` | E2E · Virchow2 ViT-H/14 + EMA + spatial | 0.610 | Needs gated Virchow2 base weights |
| `stagewise_resnet_spatial/{l1_lineage,l2_tumour,l2_immune,l2_stromal}/best_checkpoint.pt` | `saved_models/stagewise_spatial/<task>/` | Stagewise ResNet18 + spatial features | 0.608 | 4 chained checkpoints, all needed |
| `stagewise_resnet/…` | `saved_models/stagewise/…` | Stagewise ResNet18 (no spatial) — earlier variant | 0.587 | Optional ablation |
| `flat_vit_v2/best_checkpoint.pt` | `saved_models/flat/vit_b128_v2_weights/` | Flat 13-class ViT-B/16 baseline | 0.585 | Flat baseline (no hierarchy) |

The Streamlit app **automatically downloads any missing checkpoint** from
Hugging Face on first use (cached under `saved_models/_hf_cache/`). To
warm the cache manually:

```bash
pip install huggingface_hub
huggingface-cli download Jsun0632/data3888-image-13 \
    --local-dir saved_models --local-dir-use-symlinks False
```

---

## 3. Setup & dependencies

Tested on **Ubuntu 22.04 + CUDA 12.8 + Python 3.10** (server) and
**Windows 11 + Python 3.12** (local CPU dev).

### 3.1 One-shot install (Linux + CUDA)

```bash
bash install.sh
```

This installs PyTorch (CUDA 12.8 wheels), the rest of `requirements.txt`,
and creates empty `saved_models/`, `results/`, `Data/` directories.

### 3.2 Manual install (any platform)

```bash
# 1. PyTorch — pick the wheel that matches your CUDA / OS / CPU.
#    See https://pytorch.org/get-started/locally/. Examples:
#       CUDA 12.8:  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#       CPU only:   pip install torch torchvision
pip install torch torchvision

# 2. Core deps (training + analysis + tests)
pip install -r requirements.txt

# 3. App-only extras (only if you plan to run the Streamlit app)
pip install -r app/requirements-app.txt
```

### 3.3 Dependency cheat-sheet

| Workload | Deps file | Key packages |
|---|---|---|
| Pipeline training / evaluation | `requirements.txt` + `torch` | `torch`, `torchvision`, `timm`, `transformers<5`, `huggingface_hub`, `safetensors`, `scikit-learn`, `scikit-image`, `opencv-python`, `pandas`, `matplotlib`, `tqdm` |
| Streamlit app | `app/requirements-app.txt` (in addition to `requirements.txt`) | `streamlit≥1.32`, `plotly≥5.18`, `pillow≥10`, `matplotlib≥3.7`, `huggingface_hub≥0.20` |
| Gene baseline (Xenium fetch) | `requirements.txt` | `remotezip` (for streaming the Xenium ZIP), `pandas`, `scikit-learn` |
| Report (DOCX generation) | `requirements.txt` | `python-docx` |
| Tests | `requirements.txt` | `pytest` |

---

## 4. Training pipelines

Every training script is launchable from the **project root**. Some take
plain `python <script>`, others must be run with `python -m
pipeline.<pkg>.<module>` so the relative imports inside the package
resolve. The choice below matches each script's docstring.

### 4.1 End-to-end hierarchical (`pipeline/e2e/`)  *— deployment SOTA*

Trains one shared backbone with a lineage head + 3 subtype heads + (optional)
flat-13 auxiliary head + (optional) Immune-vs-Stromal focal head, EMA on
parameters, and 5-dim spatial neighbour features.

> **Foundation-model prerequisite.** When `--model foundation` is used,
> `--foundation-checkpoint` is **required at training time** so the
> backbone starts from the pretrained SSL prior (without it the encoder
> is built with random weights — the script will run but the model
> won't learn what you expect). For Phikon the easiest path is to point
> the flag directly at the Hugging Face repo id and let `transformers`
> auto-download it on first use; for AutoDL / offline machines, mirror
> a snapshot once and point at the local directory.

```bash
# (one-off) Cache the Phikon SSL weights locally to avoid re-downloading.
huggingface-cli download owkin/phikon --local-dir pretrained/phikon

# Reproduce the deployed Phikon v7 + EMA + spatial checkpoint
python pipeline/e2e/run_train.py \
    --model foundation --foundation-name phikon \
    --foundation-checkpoint ./pretrained/phikon \
    --epochs 30 --batch-size 32 \
    --lr 2e-4 --warmup-ratio 0.1 \
    --best-criterion hier_acc \
    --split-mode spatial --spatial-tile-size 1024 \
    --metadata-dir Data/metadata_code \
    --use-spatial-features \
    --use-ema --ema-decay 0.999 \
    --flat-aux-weight 0.4 \
    --aux-immune-stromal-weight 0.5 --aux-focal-gamma 2.0 \
    --immune-weight 1.15 \
    --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
    --weight-prolif-invasive-tumor 7.0 \
    --weight-macrophages-2 5.5 \
    --weight-perivascular-like 2.5 \
    --checkpoint-dir saved_models/e2e/phikon_v7_full \
    --output saved_models/e2e/phikon_v7_full/final_model.pt
```

> If you'd rather skip the local snapshot, replace
> `--foundation-checkpoint ./pretrained/phikon` with
> `--foundation-checkpoint owkin/phikon` — `transformers.AutoModel`
> will pull the weights through Hugging Face on the first run. Either
> form works because `_load_phikon` accepts both a directory and a
> repo id.

The deployed `phikon_v7_full + EMA` recipe is a **full-backbone
fine-tune** (no LoRA) plus EMA on the parameters. An earlier LoRA
variant (`--lora-blocks 4 --lora-rank 8`) is logged in Appendix~F.1
for comparison but did not become the deployed model. The stagewise
Phikon ablation (`pipeline.stagewise.train --backbone phikon
--foundation-checkpoint ./pretrained/phikon --lora-blocks 4`) is also
detailed in `pipeline/stagewise/OPTIMIZATION_RUNBOOK.md`.

**Key arguments** (run with `--help` for the full ~80-flag reference):

| Flag | Default | Purpose |
|---|---|---|
| `--model {resnet,vit,mobilenet,foundation}` | `resnet` | Backbone. `foundation` + `--foundation-name {phikon,uni,virchow2}` picks a pathology SSL encoder |
| `--foundation-checkpoint` | `None` | **Required at training time** when `--model foundation`. Accepts a local dir (`./pretrained/phikon`) or an HF repo id (`owkin/phikon`). Omitting it gives a random-init encoder — the script will still run but the model won't learn properly. |
| `--use-ema` / `--ema-decay` | off / `0.999` | Maintain an exponential-moving-average copy of the parameters; the saved best checkpoint uses the EMA copy. Deployed Phikon recipe sets `--use-ema --ema-decay 0.999`. |
| `--lora-blocks` / `--lora-rank` / `--lora-alpha` | `0` / `8` / `16.0` | LoRA on the last *N* foundation-backbone blocks. `--lora-blocks 0` = full fine-tune (the deployed Phikon v7 setting). Set `--lora-blocks 4` to reproduce the LoRA ablation in Appendix~F.1. |
| `--epochs` / `--batch-size` / `--lr` | `12` / `16` / `2e-4` | Standard knobs (cosine LR + warmup) |
| `--precision {fp32,bf16,fp16}` | `fp32` | `bf16` is ~2× faster on Ampere+ with identical metrics |
| `--use-spatial-features` | off | Concatenates 5-dim kNN neighbourhood (local density, kNN distances, eccentricity) — required for the deployed Phikon recipe |
| `--use-shape-features` | off | +7-dim per-cell morphology (area, eccentricity, axis ratio) |
| `--flat-aux-weight` | `0.0` | Aux 13-class flat head loss weight (0.4 in deployed model) |
| `--aux-immune-stromal-weight` | `0.0` | Focal binary head to reduce Mac2↔Stromal confusion |
| `--best-criterion {hier_acc,weighted_f1,minority_f1,loss}` | `weighted_f1` | `hier_acc` ≈ deployment metric |
| `--deferred-reweight-{start,ramp-epochs}` | `1` / `0` | Class weights start uniform, ramp after epoch N |
| `--weight-<class>` | `1.0` | Per-class CE weight (`--weight-macrophages-2`, `--weight-prolif-invasive-tumor`, …) |
| `--split-mode {spatial,random}` | `spatial` | Leakage-safe spatial split needs `--metadata-dir Data/metadata_code` |
| `--subset` | `1.0` | Fraction of training data — use `0.1` for fast smoke tests |
| `--head {linear,mlp}` | `linear` | `mlp` = 2-layer GELU+Dropout head (deployed: linear) |
| `--checkpoint-dir` / `--output` | — | Where `best_checkpoint.pt` / final weights are written |

**Deps:** `requirements.txt` only.

### 4.2 Stagewise hierarchical (`pipeline/stagewise/`)

Three steps: build splits → train 4 independent classifiers → chain at
inference time.

```bash
# Step 1 — leakage-safe spatial splits (writes pipeline/stagewise/splits/*.csv)
python -m pipeline.stagewise.split \
    --split-mode spatial \
    --metadata-dir Data/metadata_code \
    --spatial-tile-size 1024

# Step 2 — train all four hierarchy heads (L1 + 3 L2)
python -m pipeline.stagewise.train \
    --backbone resnet \
    --augmentation flip_only \
    --batch-size 128 --epochs 40 --patience 8 \
    --l1-weight-scheme sqrt_inverse \
    --l2-weight-scheme sqrt_inverse \
    --output-dir saved_models/stagewise_spatial

# Step 3 — chained inference + calibrated bias search
python -m pipeline.stagewise.e2e_test \
    --model-dir saved_models/stagewise_spatial \
    --routing soft \
    --target hierarchical_accuracy \
    --tta hflip \
    --save-dir results/stagewise/e2e_test
```

**Key training args** (`pipeline.stagewise.train --help`):

| Flag | Default | Purpose |
|---|---|---|
| `--backbone {resnet,vit,phikon}` | `resnet` | Recommended: `resnet` (the deployed stagewise model) |
| `--tasks ...` | all 4 | Subset: `l1_lineage`, `l2_tumour`, `l2_immune`, `l2_stromal`, or `flat` for the optional flat-13 baseline |
| `--batch-size` / `--epochs` / `--patience` | `128` / `40` / `8` | Stagewise recipe |
| `--backbone-lr` / `--head-lr` | `1e-4` / `1e-3` | Differential LR |
| `--augmentation {flip_only,full,none}` | `flip_only` | Mild aug — colour jitter hurts H&E |
| `--l1-weight-scheme {none,sqrt_inverse,inverse}` | `sqrt_inverse` | Class-balancing for L1 |
| `--l2-weight-scheme {none,sqrt_inverse,inverse}` | `sqrt_inverse` | Per-L2 head; deferred ramp inside the script |
| `--immune-grad-clip-norm` | `0.0` | Immune L2 trains better without gradient clipping |
| `--input-mode {full,…}` | `full` | Spatial/shape input variant selector |

**Deps:** `requirements.txt` only.

### 4.3 Flat 13-class baseline (`pipeline/flat/`)

```bash
python pipeline/flat/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 \
    --lr 2e-4 --warmup-ratio 0.1 \
    --augmentation flip_only \
    --feature-set spatial \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --cbr-path Data/metadata_code/cbr.csv \
    --checkpoint-dir saved_models/flat/vit_b128_v2_weights
```

**Key args:** `--model {vit,resnet}`, `--head {linear,mlp}`,
`--feature-set {none,spatial,spatial_shape}`,
`--class-weights {none,inverse-sqrt}`.

**Deps:** `requirements.txt` only.

### 4.4 Gene marker baseline (`pipeline/gene_baseline/`)  *— modality ceiling*

Trains a 12-gene IHC-style MLP on per-cell Xenium transcript counts
(TRAC + CD8A for T cells, MZB1 for B cells, CD68 for macrophages,
PECAM1 + VWF for endothelium, ACTA2 + MYLK for myoepithelium /
perivascular, KRT15 for basal, FOXA1 + GATA3 for luminal tumour,
POSTN for stroma). This is the "what could H&E do if it carried marker
information?" reference reported in the paper.

> ℹ️ The marker measurements are **not** part of the course-distributed
> `Data/` bundle. They come from the original 10x Genomics Xenium Output
> Bundle (cell-by-gene matrix + per-cell metadata) for the same tissue
> the H&E crops were segmented from. The helper below streams just the
> three files we need (`cell_feature_matrix.h5`, `cells.csv.gz`,
> `gene_panel.json`) instead of the multi-GB full bundle.

```bash
# 1) Stream the markers from a Xenium Output Bundle ZIP URL
python -m pipeline.gene_baseline.download_xenium \
    --url <XENIUM_OUTPUT_BUNDLE_ZIP_URL> \
    --out Data/xenium_markers

# 2) Train the 12-marker MLP
python pipeline/gene_baseline/run_train.py \
    --variant marker \
    --metadata-dir Data/metadata_code \
    --xenium-dir Data/xenium_markers \
    --epochs 60 --batch-size 256 --lr 1e-3 \
    --output-dir saved_models/gene_baseline/marker_12
```

**Deps:** `requirements.txt` (`remotezip` is used by the fetcher; `h5py`
must also be installed for the cell-feature matrix — `pip install h5py`).

### 4.5 Rare-class "fix" models (`pipeline/fix/`)

Plan A (Prolif rescue) cascade refinement experiments.

```bash
python pipeline/fix/run_train.py --config prolif_rescue   # see pipeline/fix/configs.py
```

**Deps:** `requirements.txt` only.

---

## 5. Evaluation

### 5.1 End-to-end (`pipeline/e2e/run_evaluation.py`)

```bash
python pipeline/e2e/run_evaluation.py \
    --weights saved_models/phikon_v7_full_ema/best_checkpoint.pt \
    --model foundation --foundation-name phikon \
    --foundation-checkpoint ./pretrained/phikon \
    --split test \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --use-spatial-features \
    --batch-size 32 --num-workers 4 \
    --cam-count 6 \
    --save-dir results/e2e/phikon_v7_full_ema
```

> `--foundation-checkpoint` is required for evaluation too (the
> backbone skeleton has to be built before the trained state_dict can
> be loaded into it). The same `./pretrained/phikon` directory used at
> training time works, or use `owkin/phikon` as a repo-id shortcut.

Outputs (under `--save-dir`): `confusion_lineage.png`,
`confusion_subtype_<lineage>.png` (×3), `subtype_per_class.png`,
`metrics_summary.png`, `reliability_diagram.png`,
`evaluation_summary.txt`, and Score-CAM overlays in `cams/`.

Useful flags: `--model auto` (infer backbone from checkpoint),
`--max-val-samples 2000` (quick eval), `--split val` (vs `test`),
`--precision bf16` (faster).

### 5.2 Stagewise (`pipeline.stagewise.e2e_test`)

```bash
python -m pipeline.stagewise.e2e_test \
    --model-dir saved_models/stagewise_spatial \
    --routing soft --tta hflip \
    --calibrate --target hierarchical_accuracy \
    --save-dir results/stagewise/test_calibrated
```

Produces the same set of plots and `evaluation_summary.txt` as the e2e
evaluator. Add `--no-calibrate` for an uncalibrated baseline. Per-L1
ensemble members can be passed via `--l1-checkpoints ckpt1.pt ckpt2.pt …`.

### 5.3 Flat (`pipeline/flat/run_evaluation.py`)

```bash
python pipeline/flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
    --split test --split-mode spatial \
    --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v2_weights
```

### 5.4 Cross-pipeline agreement & comparison (`scripts/`)

After at least two evaluations have written `predictions.npz`:

```bash
# Build per-cell joint outcome across the three deployed models
python scripts/cross_model_agreement.py \
    --predictions \
        results/flat/vit_b128_v2_weights/predictions.npz \
        results/e2e/phikon_v7_full_ema/predictions.npz \
        results/stagewise/test_calibrated/predictions.npz \
    --output results/findings/cross_model_agreement_test_v3

# Side-by-side report between any two pipelines
python scripts/compare_pipelines.py \
    --baseline-eval results/e2e/phikon_v7_full_ema \
    --stagewise-eval results/stagewise/test_calibrated \
    --output results/comparison/phikon_vs_stagewise.md
```

**Deps:** `requirements.txt` only.

---

## 6. Running the Streamlit app

The deployed UI demonstrates inference across all four registered
checkpoints, Score-CAM attribution, neighbour-context inspection, batch
mode, calibration / reliability views, and dataset exploration.

```bash
# 1. Make sure the app deps are installed
pip install -r app/requirements-app.txt

# 2. Launch from the project root (NOT from inside app/)
python -m streamlit run app/streamlit_app.py
```

> ⚠️ Always run from the project root. The entry point does
> `sys.path.insert(0, PROJECT_ROOT)` so `from pipeline.… import …`
> resolves; launching from `app/` breaks the imports.

### 6.1 What the app needs

| Resource | Where it looks | Behaviour if missing |
|---|---|---|
| `Data/` | Cell-class folders for the dataset-explore page and the neighbour-context panel | Single-image inference and CAMs still work via the bundled `app/assets/demo_images/`; explore page warns |
| `Data/metadata_code/cbr.csv` | 5-dim spatial features at inference | App falls back to predictions without spatial features (used by the non-spatial flat baseline path) |
| `saved_models/<entry>/best_checkpoint.pt` | Each entry in `app/core/registry.py` | Auto-pulled from <https://huggingface.co/Jsun0632/data3888-image-13> on first use; cached under `saved_models/_hf_cache/` |
| `pretrained/virchow2/` *(optional)* | Local Virchow2 base mirror | If absent, the loader tries gated HF pull (needs `huggingface-cli login` + accepted license) |

### 6.2 Sidebar mock mode

If no checkpoint is on disk for the selected pipeline / backbone combo,
the sidebar **"Use mock predictor"** toggle activates a deterministic
fake predictor so you can click through every page without GPUs or
weights. Useful for screenshots and CI.

### 6.3 Tests

```bash
python -m pytest app/tests -q
```

22 contract tests cover registry behaviour, `PredictionResult` invariants
(probability simplex, lineage↔subtype consistency), and the
`evaluation_summary.txt` parser. All green without any trained
checkpoint.

### 6.4 Regenerating bundled demo crops

```bash
python -m app.scripts.sample_demo_images   # writes 3 crops per class into app/assets/demo_images/
```

---

## 7. Reproducing report figures

The report figures are regenerated from the result files committed under
`results/` and `pca/features/`. This requires neither the `Data/` folder
nor the model checkpoints. A single command rebuilds all of them and
mirrors each into `latex_template/figures/` under its Overleaf filename:

```bash
python scripts/make_all_figures.py
```

Each figure is produced directly from the saved result files: the metric
figures parse the relevant `evaluation_summary.txt` / `summary.json` via
`scripts/_eval_io.py`, and the PCA figure reads the committed PCA
coordinates. The figures are therefore generated from the saved results
rather than from values transcribed by hand. The same steps are available
cell by cell in [`reproduce.ipynb`](reproduce.ipynb) (Stage 4).

| Figure | Producing script | Inputs (committed) | Output |
|---|---|---|---|
| Fig 1 — Hierarchical pipeline diagram | `scripts/plot_pipeline_figure.py` | self-contained | `results/findings/fig1_hierarchical_pipeline.png` |
| Fig 2 — Five-model comparison | `scripts/plot_model_comparison.py` | five `evaluation_summary.txt` / `summary.json` files | `results/findings/model_comparison.png` |
| Fig 3 — PCA, ViT vs Phikon (immune) | `pca/compare_phikon_vit.py` | `pca/features/immune/`, `pca/features/immune_phikon/` | `pca/plots/immune/12_phikon_vs_vit_scatter.png` |
| Fig 4 — Cross-model agreement | `scripts/plot_consultation_figures.py` | `results/findings/*/agreement_per_class.csv`, `*/tau_sweep.csv` | `results/findings/per_class_ambiguity.png` |
| Fig 5 — Gene baseline vs image ceiling | `scripts/plot_gene_vs_image_ceiling.py` | gene and Phikon `evaluation_summary.txt` | `results/findings/gene_vs_image_ceiling.png` |
| Appendix D — spatial-feature ablation | `scripts/plot_phikon_spatial_ablation.py` | spatial / no-spatial `evaluation_summary.txt` | `results/findings/phikon_spatial_ablation.png` |

Two figures are not part of this command because they are computed from raw
images or embeddings rather than from saved metric files. The committed
PNGs are the versions used in the report; regenerate them only if required:

| Figure | Command | Requirement |
|---|---|---|
| Appendix E — Score-CAM central focus | `python scripts/evaluate_cam_focus.py --pipeline e2e --backbone phikon --data-root Data --save-dir results/findings/cam_focus_phikon` (repeat with `--pipeline flat --backbone vit` and `--pipeline stagewise --backbone resnet` for the other two panels) | `Data/` plus the checkpoints (retrieved automatically via the model registry) |
| Appendix G — confusion clusters | `results/CONFUSION_CLUSTERS_FINDINGS.md` | Text analysis; no figure script |

Training and evaluation (sections 4–5) require the `Data/` folder, the
checkpoints, and a CUDA environment, and may need environment or path
adjustment. The report figures above do not.

---

## Citation / acknowledgements

- Xenium / 10x Genomics single-cell H&E breast-cancer atlas (Pal et al., 2021)
- Phikon — `owkin/phikon` (Filiot et al., 2023)
- Virchow2 — `paige-ai/Virchow2` (Vorontsov et al., 2024) *— gated*
- DATA3888 Interdisciplinary Project, USyd, 2025
