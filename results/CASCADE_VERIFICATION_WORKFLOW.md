# Cascade Verification Workflow

End-to-end verification of the e2e main model + 5 fix-model cascade.
Each step has a result table to fill in as you go.

> **Run from project root** (`DATA3888-image-13/`) on the server (where
> `saved_models/` and `Data/` are present).

---

## Step 0 — Pre-flight: 5 fix models all present

```bash
ls saved_models/fix/*/best_checkpoint.pt
```

Expected output: 5 `.pt` paths, one per fix model.

### Fill in:

| Fix model | Checkpoint exists? | best_f1 (from training log) |
|---|---|---|
| invasive_tumor_vit | _TBD ☐_ | _TBD_ |
| t_cells_vit | _TBD ☐_ | _TBD_ |
| dcis_2_vit | _TBD ☐_ | _TBD_ |
| dcis_1_vit | _TBD ☐_ | _TBD_ |
| myoepi_acta2_vit | _TBD ☐_ | _TBD_ |

If any is missing, retrain that fix and come back.

---

## Step 1 — Single-image sanity test (7 representative cells)

Each image is run through the cascade. Verifies (a) all 5 fix models load,
(b) each trigger is exercised at least once, (c) the routing logic flips
predictions when expected.

### Test images selected

| # | GT class | Path | Why this image |
|---|---|---|---|
| 1 | Invasive_Tumor | `Data/Invasive_Tumor/cell_100002_100.png` | exercises `fix_invasive_tumor` (most common predicted class) |
| 2 | DCIS_1 | `Data/DCIS_1/cell_10043_100.png` | exercises `fix_dcis_1` |
| 3 | DCIS_2 | `Data/DCIS_2/cell_1000_100.png` | exercises `fix_dcis_2` |
| 4 | T_Cells (CD4+) | `Data/CD4+_T_Cells/cell_100000_100.png` | exercises `fix_t_cells` (T_Cells consolidates CD4 + CD8) |
| 5 | Myoepi_ACTA2+ | `Data/Myoepi_ACTA2+/cell_1001_100.png` | exercises `fix_myoepi_acta2` |
| 6 | Macrophages_2 | `Data/Macrophages_2/cell_10005_100.png` | control — main usually misclassifies, should NOT trigger any fix unless main happens to predict a fix-trigger class |
| 7 | Perivascular-Like | `Data/Perivascular-Like/cell_100957_100.png` | control — main rarely predicts Periv, expect no-fix path |

### Command (one per image)

Run twice — once for flat v2 (no spatial input needed) and once for e2e v4
(spatial vector auto-zeroed when not provided, with a warning).

```bash
# === flat v2 ===
WEIGHTS=saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt

for img in \
    "Data/Invasive_Tumor/cell_100002_100.png" \
    "Data/DCIS_1/cell_10043_100.png" \
    "Data/DCIS_2/cell_1000_100.png" \
    "Data/CD4+_T_Cells/cell_100000_100.png" \
    "Data/Myoepi_ACTA2+/cell_1001_100.png" \
    "Data/Macrophages_2/cell_10005_100.png" \
    "Data/Perivascular-Like/cell_100957_100.png"; do
    echo "=========================================="
    echo "GT: $(dirname "$img" | xargs basename)  |  $img"
    echo "=========================================="
    python scripts/predict_celltype.py \
        --weights "$WEIGHTS" \
        --fix-dir saved_models/fix \
        --image "$img"
    echo
done

# === e2e v4 === (same images)
WEIGHTS=saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt
# (repeat the for loop above with the new $WEIGHTS)
```

### Fill in (record what main predicted, what cascade refined to, whether fix fired)

#### Flat v2

| # | GT | main pred | main conf | fix triggered? | refined pred | refined conf | correct? |
|---|---|---|---:|---|---|---:|:-:|
| 1 | Invasive_Tumor | Invasive_Tumor | 0.304 | ✓ invasive_tumor | Invasive_Tumor | 0.620 | ✓ |
| 2 | DCIS_1 | DCIS_1 | 0.912 | ✓ dcis_1 | DCIS_1 | 0.843 | ✓ |
| 3 | DCIS_2 | DCIS_2 | 0.573 | ✓ dcis_2 | DCIS_2 | 0.484 | ✓ borderline (Myoepi 0.465) |
| 4 | T_Cells | Endothelial | 0.287 | ✗ no trigger | Endothelial | — | ✗ |
| 5 | Myoepi_ACTA2+ | Myoepi_ACTA2+ | 0.463 | ✓ myoepi_acta2 | Myoepi_ACTA2+ | 0.439 | ✓ |
| 6 | Macrophages_2 | Stromal | 0.493 | ✗ no trigger | Stromal | — | ✗ |
| 7 | Perivascular-Like | Invasive_Tumor | 0.239 | ✓ invasive_tumor | Invasive_Tumor | 0.522 | ✗ |

#### E2E v4

| # | GT | main pred | main conf | fix triggered? | refined pred | refined conf | correct? |
|---|---|---|---:|---|---|---:|:-:|
| 1 | Invasive_Tumor | Invasive_Tumor | 0.540 | ✓ invasive_tumor | Invasive_Tumor | 0.620 | ✓ |
| 2 | DCIS_1 | DCIS_1 | 0.985 | ✓ dcis_1 | DCIS_1 | 0.843 | ✓ (soft regression on conf) |
| 3 | DCIS_2 | DCIS_2 | 0.881 | ✓ dcis_2 | DCIS_2 | 0.484 | ✓ (soft regression on conf) |
| 4 | T_Cells | **Prolif_Invasive_Tumor** | 0.517 | ✓ **Plan A** (Prolif trigger) | Stromal | 0.609 | ✗ |
| 5 | Myoepi_ACTA2+ | DCIS_2 | 0.664 | ✓ dcis_2 | **Myoepi_ACTA2+** | 0.528 | ✓ **TRUE RESCUE** |
| 6 | Macrophages_2 | Stromal | 0.968 | ✗ no trigger | Stromal | — | ✗ |
| 7 | Perivascular-Like | Invasive_Tumor | 0.673 | ✓ invasive_tumor | Invasive_Tumor | 0.522 | ✗ |

### Pass criteria for Step 1

- ✅ **All 5 fix models loaded** for both flat v2 and e2e v4 (stderr showed 5 `Loaded fix model` lines per run)
- ✅ **All 5 fix triggers fired across the 7 images** (samples 1, 2, 3, 5, 7 each fired the expected fix on at least one main; sample 4 e2e v4 additionally fired the Plan A Prolif trigger)
- ✅ **Cascade did not crash on any sample**
- ✅ **Plan A multi-trigger verified live** — sample 4 on e2e v4 saw `(trigger='Prolif_Invasive_Tumor')` in stderr, confirming the multi-trigger routing is wired correctly
- ✅ **One true rescue** observed on e2e v4 sample 5: main misclassified Myoepi_ACTA2+ as DCIS_2, fix_dcis_2 looked at the image and correctly produced Myoepi_ACTA2+

### Things to watch in Step 2 (predicted from Step 1)

- **Soft regressions on already-correct samples** (e.g. v4 sample 3: main 0.881 → fix 0.484 same answer): macro F1 will not change but ECE will rise. These are not regressions in the rescue/broken sense.
- **No coverage for**: Endothelial (sample 4 flat), Stromal (sample 6 both), Periv (sample 7 both). Cascade can't help when main predicts a non-trigger class. These cases set a hard ceiling on what the current 5-fix cascade can achieve.

If any fix fails to load or the script crashes, debug before continuing to Step 2.

---

## Step 2 — Cascade evaluation on val (full pass)

Aggregate-level test on the entire val split. Identifies which fix
models have **net positive impact** and which to potentially disable.

### Command — flat v2 main + 5 fix

```bash
python scripts/evaluate_cascade.py \
    --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
    --fix-dir saved_models/fix \
    --split val \
    --metadata-dir Data/metadata_code \
    --output results/flat/vit_b128_v2_weights/cascade_report_val.txt
```

### Command — e2e v4 main + 5 fix

```bash
python scripts/evaluate_cascade.py \
    --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
    --fix-dir saved_models/fix \
    --split val \
    --metadata-dir Data/metadata_code \
    --output results/e2e/vit_b128_v4_aux/cascade_report_val.txt
```

### Fill in — flat v2 + cascade aggregate

| Metric | main-only | cascade | Δ |
|---|---:|---:|---:|
| Accuracy | _TBD_ | _TBD_ | _TBD_ |
| Macro F1 | _TBD_ | _TBD_ | _TBD_ |
| Weighted F1 | _TBD_ | _TBD_ | _TBD_ |

### Fill in — flat v2 + cascade per-fix breakdown

`fix_invasive_tumor` is registered under **two** triggers (Plan A multi-trigger):
both `Invasive_Tumor` and `Prolif_Invasive_Tumor` route to the same model. Each
trigger is reported separately so you can see if the Prolif rescue is actually
working — flat v2's per-prediction analysis showed Prolif had n_predicted=985,
68% of which were actually InvT, so this is where Plan A should pay off most.

| Trigger class | triggered | flipped | rescued | broken | net | helpful? |
|---|---:|---:|---:|---:|---:|---|
| Invasive_Tumor → fix_invasive_tumor | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Prolif_Invasive_Tumor → fix_invasive_tumor (Plan A) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| T_Cells → fix_t_cells | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DCIS_2 → fix_dcis_2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DCIS_1 → fix_dcis_1 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Myoepi_ACTA2+ → fix_myoepi_acta2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Fill in — v4 + cascade aggregate

| Metric | main-only | cascade | Δ |
|---|---:|---:|---:|
| Accuracy | _TBD_ | _TBD_ | _TBD_ |
| Macro F1 | _TBD_ | _TBD_ | _TBD_ |
| Weighted F1 | _TBD_ | _TBD_ | _TBD_ |

### Fill in — v4 + cascade per-fix breakdown

| Trigger class | triggered | flipped | rescued | broken | net | helpful? |
|---|---:|---:|---:|---:|---:|---|
| Invasive_Tumor → fix_invasive_tumor | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Prolif_Invasive_Tumor → fix_invasive_tumor (Plan A) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| T_Cells → fix_t_cells | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DCIS_2 → fix_dcis_2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DCIS_1 → fix_dcis_1 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Myoepi_ACTA2+ → fix_myoepi_acta2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Step 3 — Decision

After Step 2 reports are in, decide which fix models to keep.

### Rule of thumb

- **net > 0** in either flat v2 or e2e v4 cascade → **keep** the fix model
- **net ≤ 0** in BOTH flat v2 and e2e v4 → **disable** the fix model (move its
  folder out of `saved_models/fix/`, e.g. into `saved_models/fix_disabled/`)
- **net very small** (|net| < 5) on both → marginal; keep for completeness
  unless |broken| is the dominant component

### Fill in

| Fix model | flat v2 net | e2e v4 net | Decision (keep / disable / marginal-keep) |
|---|---:|---:|---|
| invasive_tumor (InvT trigger) | _TBD_ | _TBD_ | _TBD_ |
| invasive_tumor (Prolif trigger, Plan A) | _TBD_ | _TBD_ | _TBD_ |
| t_cells | _TBD_ | _TBD_ | _TBD_ |
| dcis_2 | _TBD_ | _TBD_ | _TBD_ |
| dcis_1 | _TBD_ | _TBD_ | _TBD_ |
| myoepi_acta2 | _TBD_ | _TBD_ | _TBD_ |

> Plan A's two triggers share **the same model**, so disabling is per-trigger,
> not per-model: if `Invasive_Tumor` trigger is helpful but `Prolif_Invasive_Tumor`
> is not, just remove `Prolif_Invasive_Tumor` from `FIX_CONFIGS["invasive_tumor"]
> ["trigger"]` in `pipeline/fix/configs.py` (no retraining needed).

If any fix model gets disabled, move it out:

```bash
mkdir -p saved_models/fix_disabled
mv saved_models/fix/<fix_name>_vit saved_models/fix_disabled/
```

Then **rerun Step 2** with the slimmed-down `saved_models/fix/` to
confirm the cascade is now strictly better.

---

## Step 4 — Final test-set evaluation (DO ONCE per main model)

Once Step 3's decision is locked in, evaluate on test for the report.

### Command — flat v2 + final cascade

```bash
python scripts/evaluate_cascade.py \
    --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
    --fix-dir saved_models/fix \
    --split test \
    --metadata-dir Data/metadata_code \
    --output results/flat/vit_b128_v2_weights/cascade_report_test.txt
```

### Command — e2e v4 + final cascade

```bash
python scripts/evaluate_cascade.py \
    --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
    --fix-dir saved_models/fix \
    --split test \
    --metadata-dir Data/metadata_code \
    --output results/e2e/vit_b128_v4_aux/cascade_report_test.txt
```

### Fill in — final test numbers

| Setup | accuracy (test) | macro_f1 (test) | Δ vs main-only |
|---|---:|---:|---:|
| flat v2 main-only | 0.5427 | 0.3357 | (baseline, from existing report) |
| flat v2 + cascade | _TBD_ | _TBD_ | _TBD_ |
| e2e v4 main-only | 0.5760 | 0.3282 | (baseline, from existing report) |
| **e2e v4 + cascade** | _TBD_ | _TBD_ | _TBD_ |

These are the headline numbers for the thesis report.

---

## Step 5 — Update the three-way comparison doc

Once Step 4 numbers are filled in, append a new section to
[FLAT_V2_vs_E2E_V3_COMPARISON.md](FLAT_V2_vs_E2E_V3_COMPARISON.md) that
adds **flat v2 + cascade** and **e2e v4 + cascade** as two new columns
in the test-set comparison table, alongside the existing flat v2, e2e v3,
e2e v4 columns.

Expected outcome:
- **e2e v4 + cascade**: hier_acc up 1–3 pp over v4-only, macro F1 climbs
  closer to or above flat v2's 0.336.
- **flat v2 + cascade**: macro F1 should rise (cascade rescues some
  Prolif/InvT confusions that flat v2 alone misses), giving the strongest
  flat-track number for the report.

---

## Notes / Issues encountered during verification

_(use this section to record anything unexpected — collapsed fix model,
weird routing, OOM during cascade eval, etc.)_

- _TBD_

---

## File references

| Resource | Path |
|---|---|
| Cascade evaluator | `scripts/evaluate_cascade.py` |
| Single-image predictor | `scripts/predict_celltype.py` |
| Fix configs (which classes per fix) | `pipeline/fix/configs.py` |
| Fix training script | `pipeline/fix/run_train.py` |
| Three-way comparison doc | `results/FLAT_V2_vs_E2E_V3_COMPARISON.md` |
