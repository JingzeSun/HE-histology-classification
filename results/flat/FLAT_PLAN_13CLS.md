# Flat 13-Class Tuning Plan

Single-head 13-class classifier on Xenium H&E patches. Mirrors the old
[FLAT_TUNING_PLAN.md](FLAT_TUNING_PLAN.md) structure but redone under
the new schema.

---

## Context

**Purpose.** flat is the fair-comparison reference for the hierarchical
e2e model. flat is not the deployment candidate — its job is to tell us
how much the hierarchical structure (lineage head + aux Imm-vs-Str head
+ spatial features) is actually buying us. If flat is close to e2e, the
hierarchical machinery is doing little work and the report should say so.

**Schema changes since [FLAT_TUNING_PLAN.md](FLAT_TUNING_PLAN.md):**

1. CD4+_T_Cells (n=1453) and CD8+_T_Cells (n=1249) merged into
   `T_Cells` (n=2702). Subtypes 14 → 13.
2. Train/val/test split changed from 80/20 to **70/15/15** (spatial,
   seed=42). Final report numbers are on the held-out test set.

In the old arc, flat's best macro_f1 was 0.335 (Run B = focal loss +
class weights + label smoothing). InvT crashed in B; MLP head (C) made
Prolif collapse to 0; the combination D averaged the two without
synergy. None of A–D passed the macro_f1 ≥ 0.36 deployment gate. Under
the new 13-class setup the picture may differ — most directly, T_Cells
consolidation removes one of macro_f1's harder distinctions (CD4 vs
CD8), which should lift macro_f1 by roughly 1 pp without any change.

---

## Run Plan

Five training runs in sequence, each changing one variable cluster.
Same conventions as the e2e plan.

All commands run from project root (`DATA3888-image-13/`). Defaults:
- model: ViT-B/16, head: linear (unless specified)
- batch_size 128, lr 2.83e-4, epochs 30
- grad-clip-norm 1.0, warmup-ratio 0.1
- split-mode spatial, metadata-dir Data/metadata_code

---

### Step 0 — Sanity check (vit_b64_sanity13)

```bash
python3 flat/run_train.py \
    --model vit --head linear \
    --epochs 3 --batch-size 64 --lr 2e-4 \
    --no-augment --patience 3 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --checkpoint-dir saved_models/flat/sanity13 \
    --output saved_models/flat/sanity13/final_model.pt
```

#### Pass gate

Run completes; "Flat split: spatial | ... train=≈14k val=≈3k test=≈3k"
appears in stdout.

---

### Step 1 — Vanilla CE (vit_b128_v1_vanilla)

Plain cross-entropy on 13-class flat labels. No tricks.

#### Why

Reference for everything that follows. Also tells us the natural
T_Cells F1 (a sanity check on the merge — should be solidly above the
old CD4 / CD8 individual F1 numbers).

#### Hypothesis

- Accuracy ≈ 0.54
- macro_f1 ≈ 0.33 (~+1 pp over old vanilla 14-class 0.322 because of
  T_Cells consolidation; everything else unchanged)
- T_Cells F1 ≈ 0.55 (heuristic: pooled n=2702 with morphology fairly
  consistent → much easier than separating CD4 vs CD8)
- Mac2 F1 ≤ 0.04 (still rare, no help)
- Prolif F1 ≤ 0.10 (still rare)

#### Pass gate

Run completes; no class collapses to F1 = 0.

#### Commands

```bash
python3 flat/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --checkpoint-dir saved_models/flat/vit_b128_v1_vanilla \
    --output saved_models/flat/vit_b128_v1_vanilla/final_model.pt

python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v1_vanilla/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v1_vanilla
```

#### Result

| Metric | Value |
|---|---:|
| Accuracy | _TBD_ |
| macro_f1 | _TBD_ |
| weighted_f1 | _TBD_ |
| T_Cells F1 | _TBD_ |
| Mac2 F1 | _TBD_ |
| Prolif F1 | _TBD_ |
| InvT F1 | _TBD_ |

#### Verdict

_TBD_

---

### Step 2 — + Class weights + label smoothing (vit_b128_v2_weights)

The "Run A" of the old arc, ported. Cheapest correction — a CLI flag flip.

#### Architecture / params

Step 1 +
```
--class-weights inverse-sqrt
--label-smoothing 0.1
```

#### Why

`inverse-sqrt` is the standard mild long-tail correction; weights
shrink quadratically with class size so very rare classes (Mac2, Periv)
get a noticeable lift without dominant classes (Stromal, InvT)
collapsing. `label_smoothing=0.1` stabilises minority-class gradients.

#### Hypothesis

- macro_f1 ≈ Step 1 + 0.5–1 pp
- Mac2 F1 ≈ 2–3× Step 1 Mac2 F1 (small but real lift)
- InvT F1 may dip 1–2 pp

#### Pass gate

- macro_f1 ≥ Step 1 macro_f1
- No subtype regresses by more than 5 pp
- No subtype collapses to F1 = 0

#### Commands

```bash
python3 flat/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --checkpoint-dir saved_models/flat/vit_b128_v2_weights \
    --output saved_models/flat/vit_b128_v2_weights/final_model.pt

python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v2_weights
```

#### Result

_TBD_

#### Verdict

_TBD_

---

### Step 3 — + Focal loss (vit_b128_v3_focal)

The "Run B" of the old arc, which had the highest macro_f1 (0.335) under
14 classes but failed the InvT gate. Re-validate under 13 classes.

#### Architecture / params

Step 2 +
```
--focal-gamma 2.0
```

#### Why

Class weights and label smoothing are static — they shift the loss
landscape uniformly within each class. Focal loss adds **per-sample**
hardness reweighting: `(1 - p_t)^γ × CE`. This pushes gradient onto
the misclassified samples specifically, which is exactly what hard
minorities like Mac2 and Periv need.

#### Hypothesis

- macro_f1 ≈ Step 2 + 1 pp
- Mac2 F1 substantially up
- B_Cells F1 substantially up (focal is well known to help small
  morphologically-variable classes)
- InvT F1 may regress (focal de-emphasises easy samples — InvT has many)

#### Pass gate

- macro_f1 ≥ Step 2 macro_f1
- Mac2 F1 ≥ 0.06
- InvT F1 ≥ 0.65 (avoid catastrophic crash; old Run B got 0.69)
- No collapsed subtypes

#### Commands

```bash
python3 flat/run_train.py \
    --model vit --head linear \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --focal-gamma 2.0 \
    --checkpoint-dir saved_models/flat/vit_b128_v3_focal \
    --output saved_models/flat/vit_b128_v3_focal/final_model.pt

python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v3_focal/best_checkpoint.pt \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v3_focal
```

#### Result

_TBD_

#### Verdict

_TBD_

---

### Step 4 — Independent axis: MLP head (vit_b128_v4_mlp)

Branches off Step 2 (NOT Step 3). The "Run C" of the old arc, which
achieved best accuracy but collapsed Prolif to F1 = 0. Independent
ablation axis.

#### Architecture / params

Step 2 + `--head mlp`. **No focal loss.**

#### Why

MLP head adds dropout + a non-linearity, which usually helps the
broader subtype distinctions (eccentricity, density gradients). It is
on a different axis from focal — focal changes the loss per sample,
MLP changes the classifier capacity. Old arc's C had highest accuracy
but Prolif collapse — under 13 classes the failure mode may not repeat.

#### Hypothesis

- Accuracy ≥ Step 2 accuracy + 1 pp (broad-spectrum lift on dominant
  classes)
- macro_f1 ≈ Step 2 ± 0.5 pp (gains on dominant cancel losses on
  minorities)
- InvT F1 ≥ Step 2 InvT F1
- Prolif F1 risk: collapse possible (MLP capacity tends to subsume
  Prolif into InvT, exactly old arc's C failure)

#### Pass gate

- macro_f1 ≥ Step 2 macro_f1 - 0.5 pp
- Prolif F1 > 0 (must not collapse — else fail)

#### Commands

```bash
python3 flat/run_train.py \
    --model vit --head mlp \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --checkpoint-dir saved_models/flat/vit_b128_v4_mlp \
    --output saved_models/flat/vit_b128_v4_mlp/final_model.pt

python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v4_mlp/best_checkpoint.pt \
    --head mlp \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v4_mlp
```

#### Result

_TBD_

#### Verdict

_TBD_

---

### Step 5 — Combination: focal + MLP (vit_b128_v5_focal_mlp)

The "Run D" of the old arc — combine Steps 3 and 4. Tests whether the
two axes stack additively or just average.

#### Architecture / params

Step 2 + `--focal-gamma 2.0` + `--head mlp` (= Step 3 + MLP head, or
Step 4 + focal).

#### Why

If Steps 3 and 4 both win independently, this should stack their gains.
If only one wins, this collapses to the winner. If both win but the
combination is worse than max(Step 3, Step 4), there's a
capacity-vs-objective interaction worth reporting.

#### Hypothesis

- macro_f1 ≈ best of {Step 3, Step 4} ± 1 pp (old arc showed averaging,
  not stacking)
- Prolif F1 collapse risk (MLP's tendency) partially offset by focal's
  hardness reweighting

#### Pass gate

- macro_f1 ≥ max(Step 3, Step 4) macro_f1
- All 13 subtype F1s > 0

#### Commands

```bash
python3 flat/run_train.py \
    --model vit --head mlp \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --focal-gamma 2.0 \
    --checkpoint-dir saved_models/flat/vit_b128_v5_focal_mlp \
    --output saved_models/flat/vit_b128_v5_focal_mlp/final_model.pt

python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_v5_focal_mlp/best_checkpoint.pt \
    --head mlp \
    --split val \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_v5_focal_mlp
```

#### Result

_TBD_

#### Verdict

_TBD_

---

## Series Summary (placeholder)

| Run | Accuracy | macro_f1 | weighted_f1 | InvT F1 | Prolif F1 | T_Cells F1 | Mac2 F1 | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1 vanilla | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | reference |
| v2 weights | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | inv-sqrt + label smooth |
| v3 focal | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | + focal γ=2 |
| v4 mlp | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | branch off v2 |
| v5 focal+mlp | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | combination |

---

## Deployment Decision Criterion (flat track)

Pick the strongest of {v2, v3, v4, v5} that satisfies **all three**:

1. macro_f1 ≥ 0.34 (slightly under the old e2e gate; flat doesn't
   need to dominate, just be a credible baseline)
2. InvT F1 ≥ 0.65
3. No subtype collapses (all 13 F1s > 0.02)

The selected flat best is then compared against the e2e selected best
in the report's flat-vs-hierarchical table. **flat is not deployed in
the app.**

---

## Final Test Evaluation

After choosing the best step, run on test set:

```bash
# Substitute <chosen> with v2_weights / v3_focal / v4_mlp / v5_focal_mlp.
# Add `--head mlp` if v4 or v5.
python3 flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_<chosen>/best_checkpoint.pt \
    --split test \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --save-dir results/flat/vit_b128_<chosen>_test
```

---

## Notes for the flat-vs-hierarchical comparison

Both tracks share the same spatial split. To make the comparison clean:

- Flat `accuracy` ↔ e2e `hierarchical_accuracy` (both measure
  "predicted exact subtype"; no partial credit).
- Flat `macro_f1` ↔ e2e **subtype** macro_f1 (NOT lineage).
- Per-class F1: directly comparable (same 13 classes either way).
- Lineage macro_f1 can be derived from flat by aggregating subtype
  predictions into the 3 lineages — but flat doesn't optimise for
  lineage directly, so it is a fair-comparison "lower bound" on
  lineage performance, not a true objective.
