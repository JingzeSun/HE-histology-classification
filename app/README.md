# app/ — Streamlit demo for the cell classifier

## Quick start

From the **project root** (`DATA3888-image-13/`):

```bash
pip install -r app/requirements-app.txt
python -m streamlit run app/streamlit_app.py
```

This is the canonical launch command. Running it from the project root keeps
`from pipeline.xxx import ...` working without any `sys.path` hacks.

## Layout

```
app/
├── streamlit_app.py        Entry — overview + sidebar
├── pages/                  Auto-discovered by Streamlit (numeric prefix = order)
│   ├── 1_Single_Image.py   F1 + F2: inference + Score-CAM
│   ├── 2_Batch.py          F3: batch inference (stub)
│   ├── 3_Compare.py        F4: side-by-side metrics
│   ├── 4_Diagnose.py       F6 + F8: errors + uncertainty (stub)
│   └── 5_Explore.py        F5 + F7 + F9: dataset, features, curves
├── core/                   App-only library
│   ├── types.py            PredictionResult contract + label tables
│   ├── registry.py         MODEL_REGISTRY — single source of truth
│   ├── config.py           Paths and runtime knobs
│   ├── inference.py        Predictor ABC + Mock + per-pipeline stubs
│   ├── model_loader.py     @st.cache_resource wrappers around torch.load
│   ├── cam_helper.py       PIL-friendly CAM overlay
│   ├── results_loader.py   Parse evaluation_summary.txt
│   └── sidebar.py          Shared sidebar widget
├── assets/
│   └── demo_images/        3 samples per class, copied from Data/
├── scripts/
│   └── sample_demo_images.py
└── tests/                  Contract tests, run without checkpoints
```

## Adding a new trained model

1. Drop the checkpoint into `saved_models/<your_run>/best_checkpoint.pt`.
2. Add a `ModelEntry(...)` to `app/core/registry.py`.
3. The UI picks it up automatically. No page-level changes needed.

## Filling in the real predictors

Each pipeline has a stub class in `app/core/inference.py` that raises
`NotImplementedError`. Replace the body with real code; do not change the
return type. The contract tests in `app/tests/test_contract.py` will catch
any drift.

Suggested order:

1. **`E2EPredictor`** — easiest. Use `pipeline.e2e.models.create_model` +
   `torch.load`. CAM via `pipeline.lib.evaluation.gradcam.ScoreCAM`.
2. **`StagewisePredictor`** — load L1 + 3 L2 checkpoints, reuse the column
   re-mapping logic in `pipeline/stagewise/e2e_test.py`.
3. **`FlatPredictor`** — decide first whether to host it under
   `pipeline/stagewise/` (the new flat14) or treat the legacy `flat/` as
   archive.

## Running tests

```bash
python -m pytest app/tests -q
```

22 tests, all green without any trained checkpoint. Tests cover:

- `PredictionResult` shape / probability simplex / lineage↔subtype consistency
- registry import + lookup robustness when checkpoints are missing
- `MockPredictor` determinism
- `evaluation_summary.txt` parser

When you implement a real predictor, the same tests should keep passing.

## Mock mode

The sidebar exposes a **"Use mock predictor"** toggle. It's on by default
when no checkpoint is on disk for the selected pipeline/backbone combo. The
mock returns deterministic-but-image-dependent fake probabilities — useful
for clicking through the entire UI before any real training has finished.

## Demo images

`app/assets/demo_images/` ships 60 small samples (3 per class) so the
Single Image page works out of the box. To regenerate:

```bash
python -m app.scripts.sample_demo_images
```

## Conventions

- Every page calls `render_sidebar()` at the top so the sidebar stays in sync.
- Heavy work (model loading, large file IO) goes through `@st.cache_resource`
  in `model_loader.py` — never re-load on every widget change.
- All paths derive from `app/core/config.py`; do not hard-code paths in pages.
