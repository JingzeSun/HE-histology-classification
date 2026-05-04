# e2e 13-Class Re-Validation Plan

Hierarchical cell classification on Xenium H&E patches, redone from scratch
under the new schema. Mirrors the format of [WEEK10_EXPERIMENT_RECORD.md](WEEK10_EXPERIMENT_RECORD.md).

---

## Context

Two structural changes have happened since the F1 deployment recipe was
finalised. We can no longer treat F1 as automatically the best — the
landscape it was tuned for has shifted.

### Change 1 — Subtype merge (tutor approved)

CD4+_T_Cells (n=1453) and CD8+_T_Cells (n=1249) are merged into a single
`T_Cells` class. Subtypes go from 14 → 13.

| Lineage | Subtypes |
|---|---|
| Tumour (4) | Invasive_Tumor, Prolif_Invasive_Tumor, DCIS_1, DCIS_2 |
| Immune (4) | **T_Cells**, B_Cells, Macrophages_1, Macrophages_2 |
| Stromal (5) | Endothelial, Myoepi_ACTA2+, Myoepi_KRT15+, Perivascular-Like, Stromal |

The aux Immune-vs-Stromal head still operates at the **lineage** level
(unchanged binary head), so its design rationale is preserved.

### Change 2 — Three-way split (70 / 15 / 15)

Old setup: 80 / 20 train / val, with `run_evaluation.py` reporting on val.
New setup: 70 / 15 / 15 train / val / test (spatial group-aware,
seed=42); val is for checkpoint selection during training, test is held
out and only touched at final eval (`run_evaluation.py --split test`).

### What this means for F1's design

- **T_Cells absorbs the two largest Immune subtypes (now n=2702)**,
  removing the CD4-vs-CD8 distinction the model previously had to make.
  The Immune head's job got easier.
- **The hard minorities are unchanged in absolute terms**:
  Mac2 (n=286), Periv (n=151), Prolif (n=656). These still need help.
- **The aux Imm-vs-Str head's contribution may shrink**: a chunk of
  Mac2 → Stromal lineage misrouting in the old arc was driven by
  Mac2 sharing the Immune head with two large T-cell classes. With
  T_Cells consolidated, the Immune head has more capacity to model Mac2.
- We therefore re-derive the recipe step by step. **It is genuinely
  possible that a leaner config (e.g. v3 below, defer without aux head)
  is now competitive with or better than the full F1 stack.**

### Reference numbers (for comparison only — different schema)

Old F1 on val (14-class, 80/20):
hierarchical_acc 0.5440, lineage macro_f1 0.7064, subtype macro_f1 0.3065,
Mac2 F1 0.0603, InvT F1 0.7449, Mac2 lineage_recall 0.34.

These cannot be directly compared — different number of classes, different
test pool. They are quoted only as a rough orientation.

---

## Run Plan

Five training runs in sequence. **Each run changes ONE variable cluster
relative to the previous run.** A failing gate means: STOP, investigate
the regression, do not advance.

All commands are run from project root (`DATA3888-image-13/`). Defaults
not stated explicitly:
- model: ViT-B/16 ImageNet pretrained (fine-tuned), linear subtype head
- batch_size 128, lr 2.83e-4, epochs 30
- subtype-weight 2.0, grad-clip-norm 1.0, warmup-ratio 0.1
- split-mode spatial, metadata-dir Data/metadata_code
- seed 3888 (run_train default), data split seed 42 (build_loaders default)

---

### Step 0 — Sanity check (vit_b64_sanity13)

3-epoch + 10% subset run to verify the pipeline plumbs through with the
new schema and split. ~5 minutes on a 4070.

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 3 --batch-size 64 --lr 2e-4 \
    --subset 0.1 --no-augment --patience 3 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --checkpoint-dir saved_models/e2e/vit_b64_sanity13 \
    --output saved_models/e2e/vit_b64_sanity13/final_model.pt
```

#### Expected
- "Split mode: spatial | ... train=≈14k val=≈3k test=≈3k" line in stdout.
- Loss decreasing across the 3 epochs.
- No crashes.

#### Pass gate
The run finishes without error. Numbers don't matter at this stage —
only the wiring.

---

### Step 1 — Vanilla baseline (vit_b128_v1_vanilla)

Pure CE on 13-class subtypes, no class weights, no aux head, no spatial
features. Establishes the reference under the new schema and lets us
attribute every later gain.

#### Architecture / params

Defaults only (other than batch/lr/epochs).

#### Why

Without a fresh vanilla number we have nothing to compare against — the
old "vanilla" was 14-class, different. We need to know, e.g., whether
T_Cells is now so easy that the simple model already does well.

#### Hypothesis

- macro_f1 ≈ 0.30 (similar to old vanilla scaled for the merge)
- T_Cells F1 ≥ 0.45 (large class, easy)
- Mac2 F1 ≤ 0.04 (still rare, no help)
- Hierarchical_acc ≈ 0.55 (T_Cells consolidation may push slightly higher)

#### Pass gate

Training completes; no class collapses to F1 = 0. Numerical thresholds
are not enforced — this is a reference, not a candidate.

#### Commands

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --best-criterion weighted_f1 \
    --checkpoint-dir saved_models/e2e/vit_b128_v1_vanilla \
    --output saved_models/e2e/vit_b128_v1_vanilla/final_model.pt \
    --split-export saved_models/e2e/vit_b128_v1_vanilla/split_manifest.csv

python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_v1_vanilla/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/e2e/vit_b128_v1_vanilla
```

#### Result

| Metric | Value |
|---|---:|
| Lineage macro F1 | _TBD_ |
| Subtype macro F1 | _TBD_ |
| Hierarchical accuracy | _TBD_ |
| InvT F1 | _TBD_ |
| Prolif F1 | _TBD_ |
| T_Cells F1 | _TBD_ |
| B_Cells F1 | _TBD_ |
| Mac1 F1 | _TBD_ |
| Mac2 F1 | _TBD_ |
| Periv F1 | _TBD_ |

#### Verdict

_TBD — fill in after running, then proceed to Step 2._

---

### Step 2 — + Class weights & lineage-level Immune weight (vit_b128_v2_weights)

Same as Step 1 plus the calibrated minority weights. **Single variable
cluster: subtype + lineage class weights.**

#### Architecture / params

Step 1 + the following CLI flags:
```
--weight-prolif-invasive-tumor 5.0
--weight-macrophages-2         5.5
--weight-perivascular-like     2.5
--immune-weight                1.3
```

#### Why

These three subtypes are the persistent hard minorities and are unchanged
by the T-cell merge. The 5.0 / 5.5 / 2.5 values are calibrated from the
old arc (F1 ran with 5.0 / 5.5 / 2.5; the original v2 used 7.0 / 5.5 /
2.5 and crashed InvT). `--immune-weight 1.3` mildly boosts Immune at the
lineage head — needed because the lineage layer historically routes
borderline Mac1/Mac2 to Stromal.

#### Hypothesis

- Mac2 F1 doubles vs Step 1 (rough target ≥ 0.04)
- Prolif F1 substantially up (≥ 0.10)
- InvT F1 may regress 1–3 pp (focal-style cost of weight redistribution)
- Lineage macro_f1: ± 1 pp

#### Pass gate

- Mac2 F1 ≥ 2× Step 1 Mac2 F1
- InvT F1 ≥ 0.65 (avoid catastrophic crash)
- macro_f1 ≥ Step 1 macro_f1 - 1 pp

#### Commands

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --best-criterion weighted_f1 \
    --weight-prolif-invasive-tumor 5.0 \
    --weight-macrophages-2 5.5 \
    --weight-perivascular-like 2.5 \
    --immune-weight 1.3 \
    --checkpoint-dir saved_models/e2e/vit_b128_v2_weights \
    --output saved_models/e2e/vit_b128_v2_weights/final_model.pt

python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_v2_weights/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/e2e/vit_b128_v2_weights
```

#### Result

_TBD_

#### Verdict

_TBD_. If gate fails (e.g. InvT crashes), reduce
`--weight-prolif-invasive-tumor` to 3.0 and rerun before advancing.

---

### Step 3 — + Deferred reweighting (vit_b128_v3_defer)

Same as Step 2 plus deferred onset of class weights. **Single variable:
when the loss weights kick in.**

#### Architecture / params

Step 2 + the following:
```
--deferred-reweight-start       5
--deferred-reweight-ramp-epochs 3
```

(Loss weights are 1.0 for epochs 1–4, then ramp linearly to their target
values over epochs 5–7, fully on from epoch 8.)

#### Why

In the old arc, applying heavy class weights from epoch 0 destabilised
the backbone before it had learned a stable representation, causing InvT
to crash. Deferring lets the backbone form a feature space first, then
applies the long-tail correction.

#### Hypothesis

- InvT F1 recovers to ≥ 0.72 (vs Step 2's possible regression)
- Mac2 F1 stays close to Step 2 (the deferred schedule shouldn't undo
  the gain — the model gets fewer epochs of weighted training but with
  a stabler backbone)
- Lineage macro_f1 ≥ Step 2 lineage macro_f1

#### Pass gate

- InvT F1 ≥ 0.72
- Mac2 F1 ≥ Step 2 Mac2 F1 - 1.5 pp
- macro_f1 ≥ Step 2 macro_f1 - 0.5 pp

This step is the "v2_b64_defer-equivalent" under new schema. **If it
passes, it is itself a deployment candidate** — minimum complexity, no
architectural additions.

#### Commands

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --best-criterion weighted_f1 \
    --weight-prolif-invasive-tumor 5.0 \
    --weight-macrophages-2 5.5 \
    --weight-perivascular-like 2.5 \
    --immune-weight 1.3 \
    --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
    --checkpoint-dir saved_models/e2e/vit_b128_v3_defer \
    --output saved_models/e2e/vit_b128_v3_defer/final_model.pt

python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_v3_defer/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/e2e/vit_b128_v3_defer
```

#### Result

_TBD_

#### Verdict

_TBD_

---

### Step 4 — + Aux Imm-vs-Str head + spatial features (vit_b128_v4_aux)

Step 3 plus the F1 architectural addition. **Two variables added together
because the aux head is meaningless without spatial context to feed it
on hard cases.**

#### Architecture / params

Step 3 + the following:
```
--use-spatial-features
--aux-immune-stromal-weight  0.5
--aux-focal-gamma            2.0
--aux-fusion-threshold       0.15
```

Add `--best-criterion minority_f1 --best-minority-weight 0.5` so the
checkpoint selector penalises Mac2/Prolif collapse rather than just
optimising weighted F1.

#### Why

The aux Imm-vs-Str binary head with focal loss directly attacks the
"Mac2 is routed to Stromal head and then necessarily misclassified"
failure mode. 5-dim spatial neighbour features give the aux head a
signal beyond the H&E patch (e.g. local cell density, Immune-cluster
indicators) for the borderline cases.

In the old arc this step alone ("Run E") regressed InvT — the new
architecture is a moving target the loss weights are not yet calibrated
for. **Expect a similar partial regression here.** Step 5 fixes it.

#### Hypothesis

- Mac2 lineage_recall jumps +10–20 pp (aux head working as designed)
- Mac2 F1 modestly up vs Step 3 (~+1 pp)
- InvT F1 may drop 5–15 pp (architecture-vs-loss miscalibration)
- Hierarchical accuracy may drop 2–5 pp temporarily

#### Pass gate

- Mac2 lineage_recall ≥ Step 3 Mac2 lineage_recall + 10 pp
- Lineage macro_f1 ≥ Step 3 lineage macro_f1 - 1 pp

(Subtype-level metrics may regress here — that's expected and fixed in
Step 5. We gate only on whether the architectural addition works at the
lineage layer.)

#### Commands

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --best-criterion minority_f1 --best-minority-weight 0.5 \
    --weight-prolif-invasive-tumor 5.0 \
    --weight-macrophages-2 5.5 \
    --weight-perivascular-like 2.5 \
    --immune-weight 1.3 \
    --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
    --use-spatial-features \
    --aux-immune-stromal-weight 0.5 \
    --aux-focal-gamma 2.0 \
    --aux-fusion-threshold 0.15 \
    --checkpoint-dir saved_models/e2e/vit_b128_v4_aux \
    --output saved_models/e2e/vit_b128_v4_aux/final_model.pt

python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --use-spatial-features \
    --aux-fusion-threshold 0.15 \
    --save-dir results/e2e/vit_b128_v4_aux
```

#### Result

_TBD_

#### Verdict

_TBD_. Independent of subtype regression, decide whether the aux head is
worth keeping. Possible interesting outcome: under 13 classes the
T_Cells consolidation already pushes Mac2 lineage_recall high enough that
the aux head adds little — in which case **revert to Step 3 as the
deployment candidate** and skip Step 5.

---

### Step 5 — + Targeted sampler + stain-aug + drop ElasticTransform (vit_b128_v5_F1)

Final F1-equivalent recipe. **Two augmentation tweaks + one minimal
sampler boost on Mac2 only.**

#### Architecture / params

Step 4 + the following:
```
--subtype-balanced-sampling targeted
--sampler-boost-mac2 1.2
--stain-aug
--no-elastic-transform
```

(All other sampler boosts left at default 1.0 — they were proven harmful
or neutral in the old arc.)

#### Why

- Mac2 sampler boost 1.2× doubles Mac2's batch frequency without
  meaningfully undersampling dominant classes (compound effect with
  weight=5.5 = 6.6× < the 9.1× threshold that crashed InvT).
- HED stain jitter is cheap H&E robustness — preserves morphology.
- ElasticTransform destroys nuclear shape / eccentricity, which is
  exactly the signal distinguishing round Immune from elongated Stromal.
  Drop it.
- GaussianBlur is kept on (default) — it simulates microscope defocus
  without harming morphology.

#### Hypothesis

- Mac2 F1 ≥ Step 3 Mac2 F1 + 1 pp (sampler + aux head + augmentation
  improvements compound)
- InvT F1 ≥ 0.72 (sampler boost on Prolif left at 1.0 to avoid the
  compound gradient amplification that crashed InvT in the old arc)
- Hierarchical accuracy recovers to ≥ Step 3 hierarchical accuracy

#### Pass gate

- macro_f1 ≥ best of {Step 3, Step 4} macro_f1
- Mac2 F1 ≥ Step 3 Mac2 F1
- InvT F1 ≥ 0.72
- All 13 subtype F1s > 0 (no collapses)

#### Commands

```bash
python3 pipeline/e2e/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --best-criterion minority_f1 --best-minority-weight 0.5 \
    --weight-prolif-invasive-tumor 5.0 \
    --weight-macrophages-2 5.5 \
    --weight-perivascular-like 2.5 \
    --immune-weight 1.3 \
    --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
    --use-spatial-features \
    --aux-immune-stromal-weight 0.5 \
    --aux-focal-gamma 2.0 \
    --aux-fusion-threshold 0.15 \
    --stain-aug --no-elastic-transform \
    --subtype-balanced-sampling targeted \
    --sampler-boost-mac2 1.2 \
    --checkpoint-dir saved_models/e2e/vit_b128_v5_F1 \
    --output saved_models/e2e/vit_b128_v5_F1/final_model.pt

python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_v5_F1/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --use-spatial-features \
    --aux-fusion-threshold 0.15 \
    --save-dir results/e2e/vit_b128_v5_F1
```

#### Result

_TBD_

#### Verdict

_TBD_

---

## Series Summary (placeholder)

Fill in after each step finishes.

| Run | Lineage F1 | Subtype F1 | Hier acc | InvT F1 | Mac2 F1 | Mac2 lin_recall | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| v1 vanilla | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | reference |
| v2 weights | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | + class weights |
| v3 defer | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | + deferred reweight |
| v4 aux | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | + aux Imm-Str + spatial |
| v5 F1 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | full F1-equiv |

---

## Deployment Decision Criterion

The deployment model is the strongest of {v3, v4, v5} that satisfies
**all three**:

1. macro_f1 ≥ max(macro_f1 across all five steps)
2. InvT F1 ≥ 0.70
3. No collapsed subtypes (all 13 F1s > 0.02)

Tie-breaker: highest Mac2 F1.

If v3 wins, the report's main finding is _"after the T_Cells merge, the
hierarchical structure alone (no aux head, no spatial features) is
sufficient — the architectural additions that helped under 14 classes
are no longer needed"_. If v4 or v5 wins, those additions are still
contributing and we ship the corresponding recipe.

---

## Final Test Evaluation

Run on the held-out test set ONCE, only after the deployment candidate
is chosen. This is the unbiased number for the report.

```bash
# Substitute <chosen> with v3_defer / v4_aux / v5_F1 as decided above.
python3 pipeline/e2e/run_evaluation.py \
    --weights saved_models/e2e/vit_b128_<chosen>/best_checkpoint.pt \
    --split test \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --use-spatial-features \
    --aux-fusion-threshold 0.15 \
    --save-dir results/e2e/vit_b128_<chosen>_test
```

(Drop `--use-spatial-features` and `--aux-fusion-threshold 0.15` if the
chosen step did not use them, i.e. v3.)

---

## Deferred — Only if v5 Underwhelms

If v5 fails its gate, consider before settling for v3 / v4:

### F. + Tum-vs-Str aux head (Plan H from old arc)

Adds a parallel Tumour-vs-Stromal binary head to fix Myoepi → Tumour
misrouting. Expected to improve Myoepi F1 by 5–10 pp without affecting
Mac2. Run only if the report needs Myoepi performance.

### G. Foundation backbone (UNI / Phikon, frozen)

Replace ImageNet ViT with H&E-pretrained encoder. In the old arc this
did not break Mac2 collapse — likely won't help here either, but kept
as last resort.

### H. Inference-time threshold calibration

Per-class decision threshold tuning on val set. Trades precision for
recall. Could push Mac2 F1 ~0.02–0.04 higher without retraining.
