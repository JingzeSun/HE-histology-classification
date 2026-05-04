# Flat 14-Class Tuning Plan

Hierarchical Cell Classification on Xenium H&E Patches — flat baseline strengthening round.

---

## Starting Point

Current `flat/vit_b128` configuration:

| Aspect | Value |
|---|---|
| Backbone | ViT-B/16 ImageNet pretrained |
| Head | Linear |
| Loss | Plain CE (`class_weights=None`, `label_smoothing=0.0`) |
| Sampler | `shuffle=True` (uniform) |
| Optimizer | AdamW, differential LR (backbone 0.1×, projection 0.5×, head 1.0×) |
| Schedule | warmup-cosine, `warmup_ratio=0.1`, `epochs=30`, `patience=15` |
| Batch / LR | 128 / 2.83e-4 |
| Augmentation | RandomResizedCrop(0.8–1.0), HFlip+VFlip, Rotation(90°), ColorJitter, RandomGrayscale(0.05) |
| Selection | Best val `macro_f1` |

### Result ([evaluation_summary.txt](results/flat/vit_b128/evaluation_summary.txt))

| Metric | Value |
|---|---|
| Accuracy | 0.5373 |
| Macro F1 | 0.3217 |
| Weighted F1 | 0.5137 |
| Mac2 F1 | **0.020** (4 / 286 correct, 175 → Stromal) |
| Prolif F1 | **0.056** (collapsed) |
| Periv F1 | 0.151 |
| CD8+ F1 | 0.143 |
| Myoepi_ACTA2+ / KRT15+ F1 | 0.297 / 0.333 (already strong without tricks) |
| InvT F1 | 0.756 (does NOT need help on Tumour) |

### Comparison vs hierarchical F1 deployment

- Flat overall accuracy is only 0.7 pp below F1's `hierarchical_acc`.
- Flat `macro_f1` (0.322) is **+1.5 pp above** F1's *subtype* `macro_f1` (0.307).
- Flat **WINS** on Myoepi (+10 pp) and Periv (+9 pp).
- Flat **LOSES** on Mac2 (3× worse) and CD8+ (-7 pp).
- Current flat is a "vanilla CE no tricks" baseline → understates flat's real ceiling.

### Goal

Strengthen the flat baseline so the hierarchical-vs-flat comparison is fair. Recover Mac2 / Prolif / Periv (which collapsed under vanilla CE) while preserving InvT / DCIS / Myoepi / Stromal.

---

## Pre-experiment — Sanity Check

Confirm whether the current `vit_b128` run was vanilla CE or already used `--class-weights inverse-sqrt`. If the latter, **Run A is redundant** — jump to Run B.

```bash
# Look for the two key flags in the most recent training log
grep -E "class.weights|label.smoothing|class weights" \
    saved_models/flat/vit_b128/*.log saved_models/flat/vit_b128/*.txt 2>/dev/null

# Or print the saved checkpoint's epoch/best_f1 history if it was logged into the .pt
python -c "
import torch
ck = torch.load('saved_models/flat/vit_b128/best_checkpoint.pt', map_location='cpu')
print('keys:', list(ck.keys()) if isinstance(ck, dict) else 'raw state_dict')
if isinstance(ck, dict) and 'history' in ck:
    for h in ck['history']:
        print(h)
"
```

If unclear from the log, just go ahead with Run A — the cost of one redundant run is small.

---

## Run A — Class Weights + Label Smoothing

Cheapest baseline correction. **Pure CLI flag flip, no code changes.**

### Architecture / params

Same as current EXCEPT:
- `--class-weights inverse-sqrt` (was `none`)
- `--label-smoothing 0.1` (was `0.0`)

### Why

Two zero-cost interventions stacked. `inverse-sqrt` is the standard long-tail default; `label_smoothing=0.1` stabilises generalisation on noisy minority gradients. Tests whether vanilla CE is the only thing holding flat back.

### Hypothesis

- `macro_f1`: 0.32 → ~0.36 (+3-4 pp)
- Mac2 F1: 0.02 → 0.04-0.06
- Prolif F1: 0.06 → 0.10-0.15
- InvT / DCIS / Myoepi: should NOT regress more than 1-2 pp

### Pass gate

`macro_f1 ≥ 0.34` AND no per-class F1 drop > 5 pp vs current.

### Commands

```bash
# Train
python flat/run_train.py \
    --model vit \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --checkpoint-dir saved_models/flat/vit_b128_A \
    --output saved_models/flat/vit_b128_A/final_model.pt

# Evaluate
python flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_A/best_checkpoint.pt \
    --save-dir results/flat/vit_b128_A
```

### Result

| Metric | Vanilla | A | Δ |
|---|---|---|---|
| Accuracy | 0.5373 | 0.5360 | -0.13 pp |
| Macro F1 | 0.3217 | **0.3270** | +0.53 pp |
| Weighted F1 | 0.5137 | 0.5172 | +0.35 pp |
| Balanced acc | — | 0.3303 | (new) |
| Top-2 acc | — | 0.6916 | (new) |
| ECE | — | 0.0692 | (new) |
| Lineage acc (derived) | — | 0.7198 | (new) |
| Lineage macro F1 (derived) | — | 0.6849 | (new) |

Per-class F1 (Vanilla → A):

| Class | Vanilla | A | Δ |
|---|---|---|---|
| Invasive_Tumor | 0.7562 | 0.7406 | -1.56 pp |
| Prolif_Invasive_Tumor | 0.0560 | **0.0860** | +3.00 pp |
| DCIS_1 | 0.6195 | 0.6277 | +0.82 pp |
| DCIS_2 | 0.7270 | 0.7227 | -0.43 pp |
| CD4+_T_Cells | 0.3341 | **0.3766** | +4.25 pp |
| CD8+_T_Cells | 0.1433 | 0.1593 | +1.60 pp |
| B_Cells | 0.1032 | 0.1125 | +0.93 pp |
| Macrophages_1 | 0.0987 | 0.0892 | -0.95 pp |
| **Macrophages_2** | 0.0201 | **0.0527** | **+3.26 pp (2.6×)** |
| Endothelial | 0.2276 | 0.1907 | **-3.69 pp** ← regression |
| Myoepi_ACTA2+ | 0.2967 | 0.3091 | +1.24 pp |
| Myoepi_KRT15+ | 0.3329 | 0.3193 | -1.36 pp |
| Perivascular-Like | 0.1506 | 0.1373 | -1.33 pp |
| Stromal | 0.6376 | 0.6543 | +1.67 pp |

### Verdict

**FAIL on the macro_f1 ≥ 0.34 gate** (achieved 0.327, 1.3 pp short).

Hypothesis was "macro_f1: 0.32 → ~0.36 (+3-4 pp)"; reality was +0.5 pp. inverse-sqrt's weight ratio (Mac2 / InvT ≈ 4.5×) is too mild to move the needle on the smallest minorities — Mac2 only reached 0.053 (lower end of predicted 0.04-0.06 range) and Prolif only 0.086 (below predicted 0.10-0.15).

Pattern: the cheapest interventions only meaningfully moved very rare classes (Mac2 +3.3 pp, Prolif +3.0 pp, CD4+ +4.3 pp) while *medium* minorities lost ground (Endothelial -3.7, Mac1 -1.0, Periv -1.3). The class-weight redistribution pulled gradient away from those without compensating with enough boost.

→ **Move on to Run B (focal loss)**. inverse-sqrt's gentle reweighting cannot reach the 0.34 gate; a hardness-aware loss is needed.

---

## Run B — Focal Loss (+ class weights from A)

Long-tail textbook answer. **Requires one-time code change in [flat/train.py](flat/train.py).**

### Architecture / params

Same as A, plus:
- `--focal-gamma 2.0` (NEW flag)

Loss becomes class-weighted focal CE with γ=2.0. `gamma=0.0` falls back to plain CE.

### Required code change

In [flat/train.py](flat/train.py):

```python
# 1) Add helper at top of file (next to _evaluate)
def _focal_ce(logits, targets, gamma=0.0, weight=None, label_smoothing=0.0):
    if gamma <= 0.0:
        return F.cross_entropy(logits, targets, weight=weight,
                               label_smoothing=label_smoothing)
    ce = F.cross_entropy(logits, targets, weight=weight,
                         label_smoothing=label_smoothing, reduction='none')
    pt = torch.exp(-ce)
    return ((1.0 - pt) ** gamma * ce).mean()

# 2) Replace the two F.cross_entropy(...) calls in train_flat() and _evaluate()
#    with _focal_ce(..., gamma=focal_gamma, ...).

# 3) Add focal_gamma kwarg to train_flat(...) signature, default 0.0.
```

In [flat/run_train.py](flat/run_train.py):

```python
# Add CLI flag
p.add_argument("--focal-gamma", type=float, default=0.0,
               help="Focal loss gamma. 0.0 = plain CE.")

# Pass through to train_flat()
model, _ = train_flat(..., focal_gamma=args.focal_gamma)
```

### Why

Focal down-weights easy examples (high `pt`), forcing gradient onto hard samples. Mac2 / Prolif / Periv are exactly "hard hard-to-learn" classes. In hierarchical, the aux Imm-Str focal head (γ=2.0, weight=0.5) was the single largest contributor to Mac2 lineage_recall recovery — flat should benefit similarly without needing a separate aux head.

### Hypothesis

- Mac2 F1: A's value → 0.06-0.10 (might exceed hierarchical F1)
- Prolif / Periv F1: another +3-5 pp on top of A
- `macro_f1`: A + 1-2 pp
- Risk: InvT could lose 1-3 pp because focal de-emphasises easy InvT samples

### Pass gate

`macro_f1 > A` AND `Mac2 F1 ≥ 0.06` AND `InvT F1 ≥ 0.72`.

### Commands

```bash
# Train (after applying the code change above)
python flat/run_train.py \
    --model vit \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --focal-gamma 2.0 \
    --checkpoint-dir saved_models/flat/vit_b128_B \
    --output saved_models/flat/vit_b128_B/final_model.pt

# Evaluate
python flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_B/best_checkpoint.pt \
    --save-dir results/flat/vit_b128_B
```

### Result

| Metric | A | B | Δ vs A |
|---|---|---|---|
| Accuracy | 0.5360 | 0.5078 | **-2.82 pp** |
| Macro F1 | 0.3270 | **0.3351** | +0.81 pp |
| Weighted F1 | 0.5172 | 0.5088 | -0.84 pp |
| Balanced acc | 0.3303 | 0.3339 | +0.36 pp |
| Top-2 acc | 0.6916 | 0.6878 | -0.38 pp |
| ECE | 0.0692 | 0.0945 | worse |
| Lineage acc (derived) | 0.7198 | 0.7171 | -0.27 pp |
| Lineage macro F1 (derived) | 0.6849 | 0.6877 | +0.28 pp |

Per-class F1 (A → B):

| Class | A | B | Δ |
|---|---|---|---|
| Invasive_Tumor | 0.7406 | 0.6914 | **-4.92 pp** ← gate fail |
| Prolif_Invasive_Tumor | 0.0860 | **0.1388** | **+5.28 pp** |
| DCIS_1 | 0.6277 | 0.6160 | -1.17 pp |
| DCIS_2 | 0.7227 | 0.7109 | -1.18 pp |
| CD4+_T_Cells | 0.3766 | 0.3076 | **-6.90 pp** |
| CD8+_T_Cells | 0.1593 | 0.1846 | +2.53 pp |
| B_Cells | 0.1125 | **0.1793** | **+6.68 pp** |
| Macrophages_1 | 0.0892 | **0.1486** | **+5.94 pp** |
| Macrophages_2 | 0.0527 | 0.0669 | +1.42 pp |
| Endothelial | 0.1907 | 0.1957 | +0.50 pp (still depressed) |
| Myoepi_ACTA2+ | 0.3091 | 0.3426 | +3.35 pp |
| Myoepi_KRT15+ | 0.3193 | 0.3671 | **+4.78 pp** |
| Perivascular-Like | 0.1373 | 0.1026 | -3.47 pp |
| Stromal | 0.6543 | 0.6402 | -1.41 pp |

### Verdict

**PARTIAL — fails InvT gate (0.691 < 0.72), passes others.**

Pass-gate check:
- macro_f1 > A → 0.335 > 0.327 ✅
- Mac2 F1 ≥ 0.06 → 0.067 ✅
- InvT F1 ≥ 0.72 → 0.691 ❌ (just below)

Pattern: focal worked exactly as designed — pulled gradient onto hard samples. Big winners are the medium-hard minorities that A couldn't reach: B_Cells (+6.7), Mac1 (+5.9), Prolif (+5.3), Myoepi_KRT15+ (+4.8). But focal de-emphasised easy InvT samples too aggressively — InvT lost 4.9 pp and accuracy dropped 2.8 pp.

CD4+ regression (-6.9 pp) is a separate concern: focal pushed B_Cells to grab some CD4+ mass (CD4+→B_Cells confusion went up).

Endothelial still stuck at 0.20 — neither A nor B helped it. Needs a different intervention.

→ B is **better than A on macro_f1 but trades InvT for it**. The gate failure on InvT means B alone cannot deploy. Run D (focal + MLP) is now critical: MLP's extra capacity should let InvT survive while focal's minority benefits are preserved.

---

## Run C — MLP Head (+ class weights from A, no focal)

Tests whether the linear classifier is a capacity bottleneck. **No code changes** — already supported in [flat/run_train.py](flat/run_train.py) and [flat/models/vit_flat.py](flat/models/vit_flat.py).

### Architecture / params

Same as A, plus:
- `--head mlp` (was `linear`)

### Why

On a 14-class long-tail problem, MLP head adds dropout + a non-linearity, which usually helps small minority classes that need richer feature combinations. Independent axis from focal — kept separate so we can attribute gains.

### Hypothesis

+0.5-1.5 pp `macro_f1` over A. Mostly broad-spectrum (small lift on every class), not minority-targeted.

### Pass gate

`macro_f1 > A by ≥ 0.5 pp`.

### Commands

```bash
# Train
python flat/run_train.py \
    --model vit --head mlp \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --checkpoint-dir saved_models/flat/vit_b128_C \
    --output saved_models/flat/vit_b128_C/final_model.pt

# Evaluate (head is auto-detected from state_dict, but pass --head mlp for safety)
python flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_C/best_checkpoint.pt \
    --head mlp \
    --save-dir results/flat/vit_b128_C
```

### Result

| Metric | A | C | Δ vs A |
|---|---|---|---|
| Accuracy | 0.5360 | **0.5483** | **+1.23 pp** ← best so far |
| Macro F1 | 0.3270 | 0.3236 | -0.34 pp |
| Weighted F1 | 0.5172 | **0.5205** | +0.33 pp |
| Balanced acc | 0.3303 | 0.3392 | +0.89 pp |
| Top-2 acc | 0.6916 | 0.6922 | +0.06 pp |
| ECE | 0.0692 | 0.1200 | **worse** (overconfident MLP) |
| Lineage acc (derived) | 0.7198 | **0.7255** | +0.57 pp ← best |
| Lineage macro F1 (derived) | 0.6849 | **0.6941** | +0.92 pp ← best |

Per-class F1 (A → C):

| Class | A | C | Δ |
|---|---|---|---|
| Invasive_Tumor | 0.7406 | **0.7726** | **+3.20 pp** ← best yet |
| Prolif_Invasive_Tumor | 0.0860 | **0.0000** | **catastrophic collapse** |
| DCIS_1 | 0.6277 | 0.6223 | -0.54 pp |
| DCIS_2 | 0.7227 | 0.7181 | -0.46 pp |
| CD4+_T_Cells | 0.3766 | **0.3957** | +1.91 pp |
| CD8+_T_Cells | 0.1593 | 0.1483 | -1.10 pp |
| B_Cells | 0.1125 | **0.1634** | +5.09 pp |
| Macrophages_1 | 0.0892 | 0.0545 | -3.47 pp |
| Macrophages_2 | 0.0527 | 0.0501 | -0.26 pp |
| Endothelial | 0.1907 | **0.2307** | +4.00 pp ← recovered |
| Myoepi_ACTA2+ | 0.3091 | 0.2773 | -3.18 pp |
| Myoepi_KRT15+ | 0.3193 | 0.3196 | flat |
| Perivascular-Like | 0.1373 | 0.1271 | -1.02 pp |
| Stromal | 0.6543 | 0.6514 | -0.29 pp |

### Verdict

**FAIL — Prolif_Invasive_Tumor collapsed to 0.0.**

Pass-gate check:
- macro_f1 > A by ≥ 0.5 pp → 0.324 vs 0.327 → ❌

Confusion matrix shows the MLP head **never predicted Prolif_Invasive_Tumor** for any sample (Prolif column is all zeros across all 14 rows). All 656 GT Prolif samples → 582 routed to InvT, 37 to Endothelial, others scattered. The extra MLP capacity learned to subsume Prolif into InvT (which boosted InvT F1 to 0.77, the best in the series).

Bright side:
- **Best overall accuracy + best lineage metrics in the series.**
- Endothelial recovered (+4.0 pp), reversing A's regression.
- B_Cells, CD4+ both gained.
- InvT got a +3.2 pp boost — MLP capacity does help the easy/abundant class.

Dark side:
- Mac1 -3.5 pp, Myoepi_ACTA2+ -3.2 pp — two more regressions.
- ECE worst in series (0.12) — MLP head is overconfident on its predictions.
- macro_f1 dropped despite InvT/Endothelial gains, because the Prolif=0 single-handedly tanked it.

→ The MLP head is a **double-edged tool**: it lifts large classes but encourages "swallow the small sister class" failures. Pure C is unusable for deployment because of the Prolif collapse, but C's gains (Endothelial, InvT) are real.

The combination Run D (focal + MLP) is now the critical experiment: focal's gradient on hard samples should prevent Prolif from collapsing, while MLP's capacity preserves InvT.

---

## Run D — Focal + MLP (combination of B and C)

### Architecture / params

Same as A, plus:
- `--focal-gamma 2.0`
- `--head mlp`

### Why

If both B and C win independently, D should stack their gains. If only one wins, D collapses to the winner. If both win but D < max(B, C), there's a capacity-vs-objective interaction worth reporting.

### Hypothesis

`macro_f1 ≈ A + (B − A) + (C − A)` ≈ 0.36 + 0.02 + 0.01 = ~0.39. Becomes the new flat deployment candidate.

### Pass gate

`macro_f1 ≥ max(B, C) macro_f1`.

### Commands

```bash
# Train (requires same code change as Run B)
python flat/run_train.py \
    --model vit --head mlp \
    --epochs 30 --batch-size 128 --lr 2.83e-4 \
    --split-mode spatial --metadata-dir Data/metadata_code \
    --class-weights inverse-sqrt \
    --label-smoothing 0.1 \
    --focal-gamma 2.0 \
    --checkpoint-dir saved_models/flat/vit_b128_D \
    --output saved_models/flat/vit_b128_D/final_model.pt

# Evaluate
python flat/run_evaluation.py \
    --weights saved_models/flat/vit_b128_D/best_checkpoint.pt \
    --head mlp \
    --save-dir results/flat/vit_b128_D
```

### Result

| Metric | A | B | C | **D** |
|---|---|---|---|---|
| Accuracy | 0.5360 | 0.5078 | **0.5483** | 0.5276 |
| Macro F1 | 0.3270 | **0.3351** | 0.3236 | 0.3319 |
| Weighted F1 | 0.5172 | 0.5088 | **0.5205** | 0.5183 |
| Top-2 acc | 0.6916 | 0.6878 | 0.6922 | 0.6878 |
| ECE | 0.0692 | 0.0945 | 0.1200 | **0.1356** ← worst |
| Lineage acc | 0.7198 | 0.7171 | **0.7255** | 0.7161 |
| Lineage macro F1 | 0.6849 | 0.6877 | **0.6941** | 0.6881 |

Per-class F1 (vs A as baseline):

| Class | A | B | C | **D** | D - A |
|---|---|---|---|---|---|
| Invasive_Tumor | 0.7406 | 0.6914 | **0.7726** | 0.7568 | +1.62 |
| Prolif_Invasive_Tumor | 0.0860 | **0.1388** | 0.0000 | 0.0683 | -1.77 |
| DCIS_1 | 0.6277 | 0.6160 | 0.6223 | 0.6286 | +0.09 |
| DCIS_2 | 0.7227 | 0.7109 | 0.7181 | 0.7224 | -0.03 |
| CD4+_T_Cells | **0.3766** | 0.3076 | 0.3957 | 0.3088 | -6.78 |
| CD8+_T_Cells | 0.1593 | 0.1846 | 0.1483 | 0.1850 | +2.57 |
| B_Cells | 0.1125 | 0.1793 | 0.1634 | 0.1764 | +6.39 |
| Macrophages_1 | 0.0892 | **0.1486** | 0.0545 | 0.0840 | -0.52 |
| Macrophages_2 | 0.0527 | **0.0669** | 0.0501 | 0.0443 | -0.84 |
| Endothelial | 0.1907 | 0.1957 | **0.2307** | 0.2165 | +2.58 |
| Myoepi_ACTA2+ | **0.3091** | 0.3426 | 0.2773 | 0.2889 | -2.02 |
| Myoepi_KRT15+ | 0.3193 | 0.3671 | 0.3196 | **0.3802** | +6.09 |
| Perivascular-Like | 0.1373 | 0.1026 | 0.1271 | 0.1422 | +0.49 |
| Stromal | 0.6543 | 0.6402 | 0.6514 | 0.6446 | -0.97 |

### Verdict

**PARTIAL — passes 3/4 deployment gates, fails macro_f1 ≥ 0.36 (0.332, 2.8 pp short).**

Pass-gate check:
- macro_f1 ≥ 0.36 → 0.332 ❌
- InvT F1 ≥ 0.72 → 0.757 ✅
- Mac2 F1 ≥ 0.04 → 0.044 ✅
- (DCIS_1 + DCIS_2) weighted F1 ≥ 0.65 → 0.678 ✅
- macro_f1 ≥ max(B, C) macro_f1 → 0.332 < 0.335 (B) ❌

Pattern: D is the **average** of B and C, not the **sum**. Hypothesis was macro_f1 ≈ 0.39; reality is 0.332 (between A 0.327 and B 0.335, slightly worse than B).

What worked vs what failed:
- ✅ InvT recovered to 0.757 (above gate) — MLP capacity preserved easy class.
- ✅ Myoepi_KRT15+ best in series at 0.380 — focal + MLP both help here.
- ✅ B_Cells, Endothelial, CD8+ all improved over A.
- ❌ Prolif only 0.068 (worse than A 0.086 and B 0.139) — MLP's "swallow Prolif into InvT" tendency partially overcame focal's correction. 565 of 656 Prolif → InvT.
- ❌ CD4+ regressed -6.8 pp (same as B) — focal pushed CD4+ mass to B_Cells.
- ❌ Mac1, Mac2, Myoepi_ACTA2+ all worse than A.
- ❌ ECE 0.136, worst in series — MLP head amplifies focal's overconfidence on its own predictions.

Best individual results split across runs:
- InvT best: C (0.773)
- Prolif best: B (0.139)
- CD4+ best: C (0.396)
- B_Cells best: B (0.179)
- Mac1 best: B (0.149)
- Mac2 best: B (0.067)
- Endothelial best: C (0.231)
- Myoepi_KRT15+ best: D (0.380)

→ No single Run dominates. None pass the macro_f1 ≥ 0.36 gate.

**Conclusion of A-D phase**: Tier 1 + MLP head alone cannot reach macro_f1 = 0.36. Need to escalate to deferred experiments (E: stronger weights, F: sampler, G: spatial features) or to per-pair aux heads (which the user already proposed for InvT/Prolif, CD4/CD8, Mac1/Mac2 — those would be a Run E candidate).

---

## Series summary table (updated)

| Run | accuracy | macro_f1 | InvT F1 | Prolif F1 | Mac2 F1 | Notes |
|---|---|---|---|---|---|---|
| vanilla | 0.5373 | 0.3217 | 0.7562 | 0.0560 | 0.0201 | Baseline |
| A | 0.5360 | 0.3270 | 0.7406 | 0.0860 | 0.0527 | Cheap baseline |
| B | 0.5078 | **0.3351** | 0.6914 | **0.1388** | **0.0669** | Focal — InvT failed |
| C | **0.5483** | 0.3236 | **0.7726** | 0.0000 | 0.0501 | MLP — Prolif collapsed |
| D | 0.5276 | 0.3319 | 0.7568 | 0.0683 | 0.0443 | Focal+MLP — averages, no synergy |

---

## Summary Table

| Run | class_weights | label_smooth | focal_gamma | head | Expected macro_f1 |
|---|---|---|---|---|---|
| current (vanilla) | none | 0.0 | 0.0 | linear | **0.322** (actual) |
| A (cheap baseline) | inverse-sqrt | 0.1 | 0.0 | linear | ~0.36 |
| B (focal) | inverse-sqrt | 0.1 | 2.0 | linear | ~0.38 |
| C (MLP head) | inverse-sqrt | 0.1 | 0.0 | mlp | ~0.37 |
| D (focal + MLP) | inverse-sqrt | 0.1 | 2.0 | mlp | ~0.39 |

---

## Deployment Decision Criterion

The strongest of {A, B, C, D} that satisfies **all four**:

- `macro_f1 ≥ 0.36`
- `InvT F1 ≥ 0.72` (no Tumour regression)
- `Mac2 F1 ≥ 0.04` (matches hierarchical F1's ceiling)
- `(DCIS_1 + DCIS_2)` weighted-mean F1 ≥ 0.65

becomes the flat deployment baseline for the report's flat-vs-hierarchical comparison table.

If none satisfy, escalate to deferred experiments (E, F, G) below in order.

---

## Deferred — Only if A-D Underwhelm

### E. Stronger class weights (β=0.75)

Replace `inverse-sqrt` (β=0.5) with β=0.75 in [flat/data_utils.py:138](flat/data_utils.py#L138):

```python
def compute_inverse_class_weights(flat_counts, num_classes, beta=0.5):
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        weights[c] = 1.0 / float(max(flat_counts.get(c, 0), 1) ** beta)
    return torch.from_numpy(weights * (num_classes / weights.sum()))
```

Add `--class-weights-beta 0.75` flag.

> **Deferred because**: focal already handles "easy vs hard" reweighting. Stacking aggressive weights + focal often over-corrects (Mac2 over-predicted, InvT crashes — same compound failure mode as hierarchical experiment D).

### F. WeightedRandomSampler

Sqrt boost via [`torch.utils.data.WeightedRandomSampler`](https://pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler). **Mutually exclusive with class_weights.**

> **Deferred because**: hierarchical experiment D showed sampler boosts compound multiplicatively with loss-side reweighting and crash InvT. Only try after a "loss-side only" baseline (A-D) is established. Use either (sampler, no weights) OR (no sampler, weights), never both.

### G. Spatial neighbour features (5-dim, same as hierarchical F1)

Concatenate to ViT CLS embedding before classifier. Required for a truly fair "flat with same inputs as F1" comparison.

> **Deferred because**: requires model architecture change. A-D should establish whether tuning alone closes the gap.

### H. Two-stage training

Phase 1: freeze backbone for 5 epochs, train head only. Phase 2: unfreeze, full LR.

> **Deferred because**: differential LR (0.1× backbone) is already a soft version of this. Real two-stage helps when the head is initialised from random, not when LR is already separated.

---

## Notes for Fair Comparison with Hierarchical F1

- Spatial split is **identical** ([flat/data_utils.py](flat/data_utils.py) reuses baseline's `_split_indices_spatial`). No action needed.
- `hierarchical_acc` (F1) and flat `accuracy` are directly comparable: both count "correct subtype prediction" with no partial credit for getting lineage right but subtype wrong.
- `macro_f1` comparison: report flat `macro_f1` against F1's **subtype** `macro_f1` (currently 0.307), NOT lineage `macro_f1`. Apples-to-apples.
- Per-class comparison should always quote both numbers in the report.
