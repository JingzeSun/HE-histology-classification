# What the gene_baseline Is For

A short note clarifying the role of `pipeline/gene_baseline/` in this thesis,
since it is easy to mistake for a deployable model.

## Direct answer

The gene_baseline is **not** used to predict cell types from H&E images. It
**cannot**: its input is a vector of Xenium gene-expression counts, not pixels.
It exists in this thesis purely as an **information ceiling** — a reference
number that the H&E-based pipelines (`flat`, `e2e`, `stagewise`, `hybrid`) are
benchmarked against.

| Model            | Input                    | Output           | Role                              |
|------------------|--------------------------|------------------|-----------------------------------|
| **gene_baseline**| 12–33 gene-expression counts (per cell, from Xenium) | 13-class cell type | Thesis-only reference / upper bound |
| flat / e2e / stagewise / hybrid | 224×224 H&E patch | 13-class cell type | The actual deployable models |

To classify a new, unseen cell from an H&E whole-slide image, you always run
one of the H&E pipelines. The gene_baseline cannot help, because at deployment
time you have only H&E pixels — no spatial-transcriptomics measurement.

## What "information ceiling" means here

The gene_baseline answers a meta-question:

> *If we set aside the pixel modality entirely and look directly at the
> transcriptomic ground-truth signal that the cell-type labels were derived
> from, how high can a classifier go on this dataset?*

Concretely, on Replicate 1:

```
gene_baseline      lineage macro F1 = 0.886 ± 0.007   ← information ceiling
H&E ViT (flat)     lineage macro F1 = 0.X
H&E stagewise      lineage macro F1 = 0.X
                                       ─────
                                       gap = 0.886 − F1_HE
```

The gap quantifies the **information differential between morphology and
transcriptomics** for this 13-class task on this dataset. That gap is the
quantity the thesis is actually about; without the gene_baseline anchor, the
H&E numbers are dimensionless ("is 0.75 good?"). With it, the H&E numbers can
be reported as a fraction of the achievable ceiling.

## Why the gene_baseline cannot be deployed

For any new patient's H&E slide, only H&E pixels are routinely available.
Generating Xenium gene counts for every cell requires:

- A specialised Xenium In-Situ machine (capital cost)
- ~24 h of run time per slide
- Probe-panel design fixed at slide-prep time
- Per-slide consumable cost in the thousands of dollars

Compared with H&E (a hundred-year-old standard stain, a few minutes per slide,
present in every pathology lab), Xenium is a **research-only** modality on
this dataset. Janesick et al. ran *paired* H&E + Xenium on the same physical
slice precisely so that researchers can train H&E models against
transcriptomic ground truth — but only the H&E-side model is the artefact you
deploy.

## How the numbers are used in the thesis

The gene_baseline contributes **one row to the comparison table** plus one
discussion paragraph:

| Modality        | Pipeline       | Lineage F1 | Subtype F1 | % of gene ceiling |
|-----------------|----------------|-----------:|-----------:|------------------:|
| **Genes (12 IHC markers)** | gene_baseline  | 0.886      | 0.578      | (reference, 100%) |
| H&E pixels      | flat (ViT)     | 0.X        | 0.X        | X%                |
| H&E pixels      | e2e            | 0.X        | 0.X        | X%                |
| H&E pixels      | stagewise      | 0.X        | 0.X        | X%                |
| H&E pixels      | hybrid (multimodal) | 0.X   | 0.X        | X%                |

Reading the table:

- If H&E approaches 100% of the gene ceiling → headline claim:
  *morphology preserves nearly all of the transcriptomic signal for this task,
  supporting H&E-only deployment.*
- If H&E is well below the ceiling → headline claim:
  *morphology loses N% of the transcriptomic signal, motivating multimodal or
  IHC-augmented workflows.*

Either reading is a publishable finding. Without the gene_baseline reference,
neither claim is quantitatively supported.

## Analogy

> Imagine training a vision model that classifies dog breeds from photos.
> Photos are the cheap, ubiquitous modality (every phone has a camera). DNA
> tests are the expensive, accurate modality (gold-standard for breed but
> impractical at scale).
>
> A research dataset that paired photos with DNA tests would let you train
> the photo model against DNA-derived labels. You would also report a
> *DNA-only baseline* — not because anyone deploys DNA testing in clinics,
> but because it tells the reader: "here is the upper bound; the photo model
> got within X% of it." Without that anchor, the photo model's accuracy is
> just a bare number with no scale.
>
> The gene_baseline plays the DNA-baseline role; the H&E pipelines play the
> photo-model role; the thesis result is the gap between them.

## TL;DR

- **gene_baseline = ceiling / referee, not a player.**
- Player = your H&E pipelines (`flat`, `e2e`, `stagewise`, `hybrid`).
- The thesis is about how close the player gets to the ceiling.
- The gene_baseline is never run on a new H&E slide because (a) it does not
  take H&E as input and (b) at deployment time no Xenium measurement is
  available anyway.

For the actual robustness numbers and how to reproduce them, see
[ROBUSTNESS_NOTES.md](ROBUSTNESS_NOTES.md).
