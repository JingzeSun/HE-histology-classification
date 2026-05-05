"""(SKELETON — TO BE IMPLEMENTED)

Cell × gene dataset and DataLoaders for the gene-only baseline classifier.

Plan:
  1. Read cell_feature_matrix.h5 → sparse matrix (n_cells, n_genes).
  2. Read cells.csv.gz → cell_id + centroid coordinates.
  3. Use cbr.csv (already in Data/metadata_code/) to map cell_id → image
     patch path so we can apply the SAME spatial split as flat / e2e
     models (split-mode=spatial, seed=42). This guarantees no leakage
     between gene-baseline and image-based models.
  4. Each sample yields (gene_vector, gt_label) where gt_label is the
     13-class flat label derived from FOLDER_TO_CANONICAL + SUBTYPE_MAP
     (same as flat baseline).

Three Datasets are needed:
  * GeneFullDataset       — returns full ~313-dim gene count vector
  * GeneMarkerDataset     — returns subset of 12 marker genes
  * GeneAndImageDataset   — returns (image_tensor, gene_vector, label)
                             for the multimodal fusion experiment

TODO:
  - Decide normalisation: log1p(count) or raw counts?
    (Janesick used log + scaling; for a baseline MLP either should work.)
  - Marker-gene set (verified against gene_panel.json — all 12 present in
    the 300-gene panel):
      MARKERS = ['CD3E', 'MS4A1', 'CD68', 'CD163',
                 'KRT5', 'KRT14', 'ACTA2', 'PECAM1',
                 'KRT8', 'CDH1', 'POSTN', 'LUM']
    Substitutions vs. the textbook IHC list:
      CD3D  → CD3E   (CD3D not in panel; CD3E is the same receptor subunit)
      COL1A1→ POSTN  (no collagen genes in panel; POSTN is the strongest
                       CAF marker among available stromal genes)
      LUM   added    (gives stromal a 2nd signal channel since fibroblast
                       genes are sparse in this panel)
  - Hook into pipeline.lib.data_utils for the spatial split helper so
    train/val/test partitions are byte-identical to flat / e2e models.
"""
# from pathlib import Path
# from typing import Sequence, Optional
# import h5py, numpy as np, pandas as pd, torch
# from torch.utils.data import Dataset, DataLoader
# from pipeline.lib import config as cfg
# from pipeline.lib.data_utils import _collect_samples, _split_indices_spatial


# class GeneFullDataset(Dataset):
#     """Full gene panel (~313 dims) → 13-class label."""
#     def __init__(self, ...): ...
#     def __getitem__(self, idx): return gene_vec, label


# class GeneMarkerDataset(Dataset):
#     """Marker subset (12 IHC-equivalent markers) → 13-class label."""
#     def __init__(self, marker_names: Sequence[str], ...): ...


# class GeneAndImageDataset(Dataset):
#     """Multimodal: returns (image, gene_vec, label) for fusion model."""
#     def __init__(self, ...): ...


# def build_gene_loaders(variant: str, ...): ...
