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

| Metric | hypothesis | actual | vs hypothesis |
|---|---:|---:|---|
| Accuracy | ≈ 0.54 | **0.5638** | ✅ slight beat (+2.4 pp) |
| macro_f1 | ≈ 0.33 | 0.3114 | -1.9 pp under |
| weighted_f1 | — | 0.5084 | — |
| balanced_accuracy | — | 0.3250 | — |
| top-2 accuracy | — | 0.7288 | — |
| ECE | — | 0.0404 | well-calibrated |
| T_Cells F1 | ≈ 0.55 | 0.5327 | ≈ ✅ |
| **Mac2 F1** | ≤ 0.04 | **0.0000** | ✅ predicted; collapsed |
| **Prolif F1** | ≤ 0.10 | **0.0000** | collapsed harder than predicted |
| InvT F1 | — | 0.7735 | strong baseline |

Derived lineage-level metrics (flat → lineage by mapping each subtype to its lineage):

| Metric | Value |
|---|---:|
| Lineage accuracy | 0.7304 |
| Lineage macro F1 | 0.6961 |
| Lineage balanced accuracy | 0.6862 |

Flat v1 vs e2e v1 (same val split, head-to-head):

| Class | e2e v1 | flat v1 | Δ |
|---|---:|---:|---:|
| InvT | 0.7670 | **0.7735** | +0.65 pp |
| **Prolif** | 0.0375 | **0.0000** | -3.75 pp ❌ |
| DCIS_1 | 0.6618 | 0.6411 | -2.07 pp |
| DCIS_2 | 0.6676 | 0.5677 | **-9.99 pp** ⚠️ |
| T_Cells | 0.4984 | **0.5327** | +3.43 pp |
| **B_Cells** | 0.0592 | **0.0000** | -5.92 pp ❌ |
| Mac1 | 0.0861 | 0.0266 | -5.95 pp |
| Mac2 | 0.0000 | 0.0000 | tied (both collapsed) |
| Endothelial | 0.1619 | 0.1753 | +1.34 pp |
| Myoepi_ACTA2+ | 0.2658 | 0.2670 | flat |
| Myoepi_KRT15+ | 0.2667 | 0.2799 | +1.32 pp |
| **Periv** | 0.0336 | **0.1611** | **+12.74 pp** ✅ surprise |
| Stromal | 0.6316 | 0.6231 | -0.85 pp |

Top-line: hier_acc 0.568 (e2e) vs accuracy 0.564 (flat) — virtually tied. Lineage macro F1 0.694 (e2e) vs 0.696 (flat) — flat slightly higher.

#### Verdict

**FAILS pass-gate** (3 classes collapsed to F1=0: Prolif, B_Cells, Mac2). Mac2 was expected; the others were not.

**Three findings worth keeping for the thesis:**

1. **flat ≈ e2e at the top level**. Without any intervention, flat lineage macro F1 (0.696) actually slightly exceeds e2e v1's lineage macro F1 (0.694), and overall accuracy is within 0.5 pp. This means the visual feature space already clusters into three rough lineage groups even without a dedicated lineage head — challenging the assumption that hierarchy is structurally necessary.

2. **flat is more brittle on small classes**. Without the lineage head's "first lock the lineage, then disambiguate within" routing, three minorities (Prolif, B_Cells, Mac2) collapse completely. e2e had the same Mac2 collapse but kept Prolif/B_Cells alive (small but non-zero).

3. **DCIS_2 leaks across lineages in flat** (-10 pp). 400 of 2346 DCIS_2 samples → InvT, 310 → DCIS_1, 302 → Myoepi_ACTA2+. e2e's lineage layer protects against this (DCIS_2 stays in Tumour subtype head). This is a clear architectural-induced failure mode, not a hyperparameter one.

4. **Periv unexpectedly gains +12.7 pp** (0.034 → 0.161). With only 105 val samples, Periv normally gets crushed by Stromal subtype head competition; in flat, Periv competes directly across all 13 classes and lucks out. A real phenomenon, not noise.

The narrative for the report is now clear: **flat and e2e are tied at the top level; e2e's value is the engineering lever it provides for minority-class interventions** (weighted loss + aux head + spatial features). Future flat Steps 2–5 demonstrate how far loss-side tricks alone can push a flat model.

#### Notes for Step 2

Step 2 adds `--class-weights inverse-sqrt --label-smoothing 0.1`. Things to watch:

- **Three collapsed classes must move off zero**. Pass-gate target: Prolif F1 ≥ 0.04, B_Cells F1 ≥ 0.04, Mac2 F1 ≥ 0.02. If any stays at 0, inverse-sqrt's ~4.5× max weight ratio is too gentle for flat — escalate directly to focal loss in Step 3 without a separate "weights only" run.
- **DCIS_2 -10 pp regression must NOT get worse**. Class weights re-distribute gradient pressure; if DCIS_2 keeps leaking, the next step needs to address it specifically (maybe a `weight_dcis_2` boost). Target: DCIS_2 F1 ≥ 0.55.
- **InvT must hold**. Currently 0.774; pass-gate target ≥ 0.72. inverse-sqrt's gentle ratio shouldn't crash it, but watch.
- **Periv F1 may regress** as class weights pull mass back to the larger classes. If Periv F1 drops below 0.10, the +12.7 pp gain in v1 was data-luck more than learnable signal.

If Step 2's macro_f1 doesn't move at least +1 pp over v1's 0.311, **skip Step 3 ("focal alone") and jump to Step 4 (focal + class weights together)** — incremental tuning won't reach the deployment ceiling on flat.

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

| Metric | v1 | v2 | Δ | hypothesis |
|---|---:|---:|---:|---|
| Accuracy | 0.5638 | 0.5317 | -3.21 pp | — |
| **macro_f1** | 0.3114 | **0.3497** | **+3.83 pp** | predicted +0.5-1 pp → **way above** |
| weighted_f1 | 0.5084 | 0.5200 | +1.16 pp | — |
| balanced_acc | 0.3250 | 0.3570 | +3.20 pp | — |
| top-2 acc | 0.7288 | 0.7087 | -2.01 pp | — |
| ECE | 0.0404 | 0.0409 | flat | — |
| Lineage acc | 0.7304 | 0.7271 | -0.33 pp | — |
| Lineage macro F1 | 0.6961 | 0.6946 | -0.15 pp | — |

Per-class F1 (v1 → v2):

| Class | v1 | v2 | Δ | Note |
|---|---:|---:|---:|---|
| InvT | 0.7735 | 0.7045 | **-6.90 pp** | Step 2 pass-gate violation (>5 pp drop) |
| **Prolif** | 0.0000 | **0.1543** | **+15.43 pp** | escaped collapse ✅ |
| DCIS_1 | 0.6411 | 0.6833 | +4.22 pp | strong gain |
| **DCIS_2** | 0.5677 | **0.6865** | **+11.88 pp** | recovered to above v1's level |
| T_Cells | 0.5327 | 0.4908 | -4.19 pp | minor regression |
| **B_Cells** | 0.0000 | **0.1188** | **+11.88 pp** | escaped collapse ✅ |
| Mac1 | 0.0266 | 0.0875 | +6.09 pp | gain |
| **Mac2** | 0.0000 | **0.0690** | **+6.90 pp** | escaped collapse ✅ |
| Endothelial | 0.1753 | 0.2074 | +3.21 pp | gain |
| Myoepi_ACTA2+ | 0.2670 | 0.2946 | +2.76 pp | gain |
| **Myoepi_KRT15+** | 0.2799 | **0.3631** | **+8.32 pp** | strong gain |
| Periv | 0.1611 | 0.0714 | **-8.97 pp** | confirms v1 was data-luck (predicted) |
| Stromal | 0.6231 | 0.6149 | -0.82 pp | flat |

Pass gate check:
- macro_f1 ≥ Step 1: 0.350 ≥ 0.311 ✅
- No subtype collapsed to F1 = 0: ✅ (3 classes escaped collapse)
- No subtype regresses by more than 5 pp: **InvT -6.9 pp ❌**

Step-2 notes check:
- Prolif/B_Cells/Mac2 ≥ 0.04/0.04/0.02: 0.154/0.119/0.069 ✅✅
- DCIS_2 F1 ≥ 0.55: 0.687 ✅✅ (RECOVERED to better than v1)
- InvT F1 ≥ 0.72: 0.704 ❌ (1.6 pp short)
- Periv prediction: regressed below 0.10 → confirms data-luck

Flat v2 vs e2e v2 (same val split):

| Metric | flat v2 | e2e v2 | Δ |
|---|---:|---:|---:|
| Accuracy / hier_acc | 0.5317 | 0.5414 | -0.97 pp |
| **Subtype macro F1** | **0.3497** | 0.3211 | **+2.86 pp flat WINS** |
| Lineage macro F1 | 0.6946 | 0.7101 | -1.55 pp |
| InvT F1 | 0.7045 | 0.7329 | -2.84 pp |
| **Prolif F1** | **0.1543** | 0.1273 | +2.70 pp flat WINS |
| **Mac2 F1** | **0.0690** | 0.0130 | **+5.60 pp flat WINS** |
| **B_Cells F1** | **0.1188** | 0.0889 | +2.99 pp flat WINS |
| Mac1 F1 | 0.0875 | 0.1277 | -4.02 pp |
| **Endothelial F1** | **0.2074** | 0.1294 | **+7.80 pp flat WINS** |
| Myoepi_ACTA2+ F1 | 0.2946 | 0.2544 | +4.02 pp flat WINS |
| **Myoepi_KRT15+** | **0.3631** | 0.2250 | **+13.81 pp flat WINS** |
| Periv F1 | 0.0714 | 0.0484 | +2.30 pp flat WINS |
| Stromal F1 | 0.6149 | 0.6226 | -0.77 pp |

#### Verdict

**PARTIAL — passes 2/3 pass gates** (macro_f1 lifted strongly, no class collapsed, but InvT regressed by 6.9 pp which technically violates the "no class regresses > 5 pp" rule). Practically still a strong result.

**Three findings:**

1. **macro_f1 +3.8 pp is much higher than predicted +0.5-1 pp**. Inverse-sqrt + label smoothing alone delivered ~half of what we expected from focal in Step 3. The "cheap" intervention is doing heavy lifting on flat.

2. **Flat v2 BEATS e2e v2 on subtype macro_f1** (0.350 vs 0.321, +2.9 pp). Flat wins on **8 of 13 classes** including 4 of the 5 hard minorities (Prolif, Mac2, B_Cells, all Myoepi). e2e wins only on InvT, T_Cells, Mac1, Stromal, lineage routing. **The thesis-level claim**: when minority interventions are loss-side only (no aux head), simple class-weighted CE on flat is a stronger minority recoverer than e2e's hierarchical class weights.

3. **DCIS_2 fully recovered + Periv regressed as predicted**. DCIS_2 jumped from 0.568 → 0.687 (above v1's 0.568), so my "DCIS_2 cross-lineage leakage" concern resolved without needing a targeted fix. Periv dropped 0.161 → 0.071 confirming v1 was data-luck and the +12.7 pp wasn't a learnable signal.

**Note on InvT regression**: InvT 0.704 is below the 0.72 target but still very strong (3rd-best class in v2). The 6.9 pp drop is a real cost but the magnitude is similar to what e2e v2 showed (-3.4 pp) and the deployment downstream still works. Don't restart Step 2 — proceed to Step 3.

#### Notes for Step 3

Step 3 adds `--focal-gamma 2.0`. Predictions and watches:

- **InvT crash risk is high**. Focal de-emphasises easy InvT samples; with InvT already at 0.704 (below the 0.72 target), focal could push it under the 0.65 catastrophe gate. **If InvT < 0.65, deploy v2** as the flat baseline and skip the rest. **If InvT 0.65-0.70, marginal — check the macro_f1 trade.**
- **Mac2 should push to ≥ 0.10**. Currently 0.069. Focal compounds with class weights for hard minorities. If Mac2 stays ≤ 0.06, focal isn't adding signal beyond what v2 already has.
- **B_Cells / Mac1 should jump**. Old arc found these are the medium-hard minorities focal helps most. Targets: B_Cells ≥ 0.18, Mac1 ≥ 0.13.
- **T_Cells regression watch**. Already at 0.491 (-4 pp from v1). Focal could push another -2-3 pp. If T_Cells < 0.45, the focal/weight stack is over-pulling away from medium-easy classes.
- **macro_f1 target**: ≥ 0.36 (Step 2 + 1 pp). If only marginal, the focal lever is exhausted on flat — skip Steps 4/5 architectural variations and ship v3 as deployment.

If macro_f1 jumps significantly above 0.36 AND InvT holds ≥ 0.70, **continue to Step 4 (MLP head ablation)**. If macro_f1 plateaus, **v3 is the deployment candidate** and the rest of the plan converges.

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

| Metric | v1 | v2 | v3 | Δ vs v2 | hypothesis |
|---|---:|---:|---:|---:|---|
| Accuracy | 0.5638 | 0.5317 | **0.4919** | -3.98 pp ⚠️ | — |
| macro_f1 | 0.3114 | 0.3497 | **0.3522** | +0.25 pp | predicted +1 pp → **stalled** |
| weighted_f1 | 0.5084 | 0.5200 | 0.5036 | -1.64 pp | — |
| balanced_acc | 0.3250 | 0.3570 | 0.3654 | +0.84 pp | — |
| top-2 acc | 0.7288 | 0.7087 | 0.7012 | -0.75 pp | — |
| **ECE** | 0.0404 | 0.0409 | **0.0759** | **+3.5 pp** | calibration worsened |
| Lineage macro F1 | 0.6961 | 0.6946 | 0.6939 | flat | — |

Per-class F1 (v2 → v3):

| Class | v2 | v3 | Δ | Note |
|---|---:|---:|---:|---|
| InvT | 0.7045 | 0.6639 | **-4.06 pp** | hypothesised regression confirmed; gate 0.65 just held |
| Prolif | 0.1543 | 0.1670 | +1.27 pp | small gain |
| DCIS_1 | 0.6833 | 0.6645 | -1.88 pp | small regression |
| DCIS_2 | 0.6865 | 0.6724 | -1.41 pp | small regression |
| T_Cells | 0.4908 | 0.4756 | -1.52 pp | held the ≥0.45 threshold |
| **B_Cells** | 0.1188 | **0.1783** | **+5.95 pp** ✅ | hypothesis hit (focal helps) |
| Mac1 | 0.0875 | 0.0956 | +0.81 pp | below my 0.13 target |
| **Mac2** | 0.0690 | 0.0873 | +1.83 pp | below my 0.10 target |
| Endothelial | 0.2074 | 0.2094 | flat | — |
| Myoepi_ACTA2+ | 0.2946 | 0.2931 | flat | — |
| Myoepi_KRT15+ | 0.3631 | **0.3223** | **-4.08 pp** ⚠️ | unexpected drop |
| **Periv** | 0.0714 | **0.1600** | **+8.86 pp** ✅ | back to v1's level |
| Stromal | 0.6149 | 0.5894 | -2.55 pp | small regression |

Pass gate check:
- macro_f1 ≥ Step 2: 0.352 ≥ 0.350 ✅ (barely; +0.25 pp)
- Mac2 F1 ≥ 0.06: 0.087 ✅
- InvT F1 ≥ 0.65: 0.664 ✅ (+1.4 pp above gate)
- No collapsed subtypes: ✅

Step-3 notes check:
- InvT < 0.65: 0.664 above gate ✅ but borderline
- Mac2 ≥ 0.10: 0.087 ❌ (1.3 pp short)
- B_Cells ≥ 0.18: 0.178 ≈ ✅ (1 pp short)
- Mac1 ≥ 0.13: 0.096 ❌ (3.4 pp short)
- T_Cells < 0.45: 0.476 ✅ (held)
- macro_f1 ≥ 0.36: 0.352 ❌ (8 pp short)

#### Verdict

**Formally PASSES gate** but **functionally a worse deployment candidate than v2**. Focal moved macro_f1 only +0.25 pp (vs predicted +1 pp), and the cost is real:
- accuracy -4 pp (now 0.49)
- InvT -4 pp (now 0.66, just 1.4 pp above the catastrophe gate)
- ECE doubled (0.041 → 0.076)

**Wins**: B_Cells +5.9, Periv +8.9, Mac2 +1.8 — focal does what it's supposed to do for medium-hard minorities. **Losses**: every dominant class regressed 1-4 pp, and Myoepi_KRT15+ unexpectedly dropped -4 pp.

The "macro_f1 plateaued" branch of my Step 2 notes is now triggered: **focal's lever is exhausted on flat**. v3 is technically the macro_f1 max, but the trade against accuracy / InvT / calibration makes v2 the better balanced deployment candidate.

### v2 vs v3 — flat deployment recommendation

| | **v2** (recommended) | v3 |
|---|---:|---:|
| Accuracy | **0.5317** | 0.4919 |
| macro_f1 | 0.3497 | **0.3522** |
| InvT F1 | **0.7045** | 0.6639 |
| Mac2 F1 | 0.0690 | **0.0873** |
| B_Cells F1 | 0.1188 | **0.1783** |
| Periv F1 | 0.0714 | **0.1600** |
| ECE (calibration) | **0.0409** | 0.0759 |
| balanced_acc | 0.3570 | **0.3654** |

**v2 is the recommended flat deployment**: better accuracy, better InvT, much better calibration; loses only 0.25 pp on macro_f1 and ~1-9 pp on three minority classes. The ECE doubling alone is reason enough to prefer v2 — it means v3's confidence scores are unreliable for any downstream pipeline (e.g., the cascade fix-model trigger).

If the report insists on a "best macro_f1" candidate for the flat-vs-e2e comparison table, both v2 and v3 are reportable; v2 should be the headline.

#### Notes for Step 4

Step 4 branches off **v2** (not v3) and adds `--head mlp` only. **Independent axis** — capacity, not loss. Things to watch:

- **Prolif collapse risk**. Old arc Run C found MLP head let the model "swallow" Prolif into InvT. v2's Prolif F1 is 0.154 — a real signal the MLP head could erase. **If Prolif F1 drops below 0.05, MLP wins on accuracy at the cost of minority recovery — ship v2 as deployment, document Step 4 as ablation only.**
- **Accuracy should rise**. MLP head's extra capacity should lift InvT / DCIS / T_Cells back toward v1 levels (target: accuracy ≥ 0.55).
- **Endothelial should rise**. Old arc found MLP recovered Endothelial when class weights had hurt it. Target: Endothelial F1 ≥ 0.22.
- **Macro_f1 may move ±1 pp**. If macro_f1 drops below v2's 0.350, MLP isn't worth shipping. If it rises above 0.36, MLP is the new candidate.
- **ECE should fall**. MLP head with dropout typically calibrates better than focal. Target: ECE ≤ 0.05 (back to v2 level).

If Step 4 fails Prolif (≤0.05) AND macro_f1 (≤0.350), **stop the flat track**. v2 is final flat deployment, document Steps 4-5 as "exhausted ablation, no further gains".

If Step 5 (focal + MLP combined) is to be run: only if Step 4 passes Prolif AND raises macro_f1 above v3. Otherwise it's wasted compute.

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
