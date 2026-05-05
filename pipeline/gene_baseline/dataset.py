"""Gene-baseline dataset (Plan B — uses Janesick Fig 4b-d).

Why Plan B
----------
The H&E folder cell_ids on disk use Janesick's Barcode space
(1..167,780, from Fig. 3e-j of the Janesick et al. 2023 Nat Comm
supplement), NOT the original Xenium .h5 / cells.csv.gz cell_id space
(1..892,966). The two ID spaces are not aligned, and direct spatial
registration of fig3 vs cells.parquet was inconclusive (FFT phase
correlation collapsed to a degenerate offset, transcript-count
anchoring found only 15 candidate matches).

Fig. 4b-d in `41467_2023_43458_MOESM4_ESM.xlsx` is the only table in
this dataset where labels (`celltype`) and gene-expression columns are
already pre-aligned per cell — eliminating the cross-modality matching
risk altogether. Marker enrichment audit (2026-05-06) confirms clean
signal:

    CD8A  -> CD8+_T_Cells   (mean log1p = 1.333, top class)
    TRAC  -> CD8+/CD4+_T_Cells (≈1.13, top 2)
    MZB1  -> B_Cells        (1.306, top class)
    PECAM1-> Endothelial    (1.698, top class)
    VWF   -> Endothelial    (1.563, top class)
    MYLK  -> Myoepi_ACTA2+  (1.913, top class)
    KRT15 -> Myoepi_KRT15+  (2.050, top class)
    POSTN -> Stromal        (2.466, top class)
    FOXA1/GATA3 -> Tumour classes (top 3)

Trade-offs
----------
* cells : 87,770 in Fig 4b-d -> ~84.5k after merging CD4+/CD8+_T_Cells
          via FOLDER_TO_CANONICAL and dropping Unlabeled / hybrids /
          EXCLUDED_FOLDERS (DCs, Mast_Cells).
* genes : 33 (vs 300 in the full Xenium panel).
* split : same spatial-tile *protocol* (fractions, seed, tile size)
          as flat / e2e / stagewise, applied to Fig 4b-d's own
          (x_centroid, y_centroid). NOT byte-identical cells across
          pipelines because the H&E side and Fig 4b-d use different
          cell_id spaces.

Public API
----------
  IHC_MARKERS                     12-gene IHC-like marker subset
                                  (chosen from the 33 Fig 4b-d genes)
  ALL_SUBTYPES                    flat 13-class layout
  SUBTYPE_TO_LINEAGE_IDX, SUBTYPE_TO_LOCAL_IDX
  build_gene_data(...)            -> (gene_matrix, labels, gene_names,
                                       cell_ids, coords)
  GeneDataset                     in-memory tensor dataset
  build_gene_loaders(...)         convenience: train/val/test loaders +
                                   class_weights; returns the same
                                   bundle dict shape as before so
                                   run_train.py / run_eval.py do not
                                   need to change.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402


# 12-gene IHC-like marker subset chosen from the 33 Fig 4b-d genes.
# Each marker was verified to be the top (or top-2) per its target
# celltype in the marker-enrichment audit on 2026-05-06.
IHC_MARKERS: Tuple[str, ...] = (
    "TRAC",     # T cells (TCR alpha constant — both CD4+ and CD8+)
    "CD8A",     # CD8+ T cells
    "MZB1",     # B cells
    "CD68",     # macrophages 1 & 2
    "PECAM1",   # endothelial
    "VWF",      # endothelial
    "ACTA2",    # smooth muscle / myoepithelial / perivascular
    "MYLK",     # myoepithelial
    "KRT15",    # basal / Myoepi_KRT15+
    "FOXA1",    # luminal tumour
    "GATA3",    # DCIS / luminal tumour
    "POSTN",    # stromal / CAF
)

# Flat 13-class layout — same ordering as scripts/predict_celltype etc.
ALL_SUBTYPES: List[str] = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
SUBTYPE_TO_FLAT: Dict[str, int] = {n: i for i, n in enumerate(ALL_SUBTYPES)}
SUBTYPE_TO_LINEAGE_IDX: Dict[str, int] = {
    s: lin_idx
    for lin_idx, lin in enumerate(cfg.LINEAGES)
    for s in cfg.SUBTYPE_MAP[lin]
}
SUBTYPE_TO_LOCAL_IDX: Dict[str, int] = {
    s: local_idx
    for lin in cfg.LINEAGES
    for local_idx, s in enumerate(cfg.SUBTYPE_MAP[lin])
}

# Hybrid class names in Fig 4b-d use `&`, while config.HYBRID_SUBTYPES
# uses `and`. Both spellings get filtered out along with Unlabeled and
# anything in EXCLUDED_FOLDERS so the gene baseline only trains on the
# 13 clean classes that flat / e2e / stagewise also use.
_FIG4_HYBRIDS = {"T_Cell_&_Tumor_Hybrid", "Stromal_&_T_Cell_Hybrid"}
_FIG4_DROP_CELLTYPES = (
    set(cfg.EXCLUDED_FOLDERS)
    | set(cfg.HYBRID_SUBTYPES)
    | _FIG4_HYBRIDS
    | {"Unlabeled"}
)
_FIG4_NON_GENE_COLS = {
    "Barcode", "ROI_Membership", "celltype", "x_centroid", "y_centroid",
}


# =====================================================================
# Locate + load the Fig 4b-d sheet
# =====================================================================

def _locate_xlsx(metadata_dir: Path) -> Path:
    p = metadata_dir / "41467_2023_43458_MOESM4_ESM.xlsx"
    if not p.exists():
        raise FileNotFoundError(
            f"Janesick supplementary xlsx not found at {p}. "
            f"This file is required for the gene-baseline dataset."
        )
    return p


def _load_fig4(metadata_dir: Path) -> pd.DataFrame:
    """Read the `Fig. 4b-d` sheet, robust to dash-character variations
    in the sheet name (the original file uses an en-dash with possible
    trailing whitespace; ASCII hyphen does not match)."""
    xlsx_path = _locate_xlsx(metadata_dir)
    xls = pd.ExcelFile(xlsx_path)
    target = next(
        (s for s in xls.sheet_names
         if "Fig" in s and "4" in s and "b" in s.lower() and "d" in s.lower()),
        None,
    )
    if target is None:
        raise RuntimeError(
            f"No 'Fig. 4b-d'-like sheet in {xlsx_path}. "
            f"Sheets present: {xls.sheet_names}"
        )
    return pd.read_excel(xls, sheet_name=target)


# =====================================================================
# Core data prep
# =====================================================================

def build_gene_data(
    *,
    metadata_dir: Path,
    markers: Optional[Sequence[str]] = None,
    log_transform: bool = True,
    standardize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int], np.ndarray, np.ndarray]:
    """One-shot data prep. Returns:

        gene_matrix : (N, G) float32   — log1p + per-gene z-score (if requested)
        labels      : (N,)   int64     — flat 13-class
        gene_names  : list[str]        — column ordering of gene_matrix
        cell_ids    : list[int]        — Janesick Barcode (cell-id space)
        coords      : (N, 2) float32   — (x_centroid, y_centroid)
        roi_labels  : (N,)   object    — ROI_Membership values (e.g. "InvasiveA")

    `markers=None` -> use all 33 Fig 4b-d gene columns.
    `markers=IHC_MARKERS` -> 12-gene IHC-like subset.

    Standardisation uses global stats across all kept cells (fine for
    the H&E-comparable headline experiment; turn off for strict
    no-leakage runs).
    """
    df = _load_fig4(metadata_dir)
    print(f"[gene_baseline] Fig 4b-d raw: {len(df):,} rows", file=sys.stderr)

    # Apply config.FOLDER_TO_CANONICAL so CD4+_T_Cells / CD8+_T_Cells
    # collapse into the canonical "T_Cells" class (matches flat / e2e /
    # stagewise).
    df = df.copy()
    df["celltype"] = df["celltype"].map(
        lambda c: cfg.FOLDER_TO_CANONICAL.get(c, c)
    )

    # Filter to the 13 clean classes only.
    keep_mask = (
        ~df["celltype"].isin(_FIG4_DROP_CELLTYPES)
        & df["celltype"].isin(SUBTYPE_TO_FLAT)
    )
    df = df[keep_mask].reset_index(drop=True)
    print(f"[gene_baseline] After 13-class filter: {len(df):,} cells",
          file=sys.stderr)

    # Choose gene columns.
    all_gene_cols = [c for c in df.columns if c not in _FIG4_NON_GENE_COLS]
    if markers is not None:
        missing = [g for g in markers if g not in all_gene_cols]
        if missing:
            raise ValueError(
                f"Markers not in Fig 4b-d gene set: {missing}. "
                f"Available genes ({len(all_gene_cols)}): {all_gene_cols}"
            )
        gene_names = list(markers)
    else:
        gene_names = list(all_gene_cols)

    gene_matrix = np.ascontiguousarray(
        df[gene_names].to_numpy(dtype=np.float32, copy=True)
    )

    if log_transform:
        gene_matrix = np.log1p(gene_matrix)

    if standardize:
        mean = gene_matrix.mean(axis=0, keepdims=True)
        std = gene_matrix.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        gene_matrix = (gene_matrix - mean) / std

    labels = np.array([SUBTYPE_TO_FLAT[c] for c in df["celltype"]],
                      dtype=np.int64)
    cell_ids = df["Barcode"].astype(int).tolist()
    coords = df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
    roi_labels = df["ROI_Membership"].astype(str).to_numpy()

    return (
        gene_matrix.astype(np.float32, copy=False),
        labels,
        gene_names,
        cell_ids,
        coords,
        roi_labels,
    )


# =====================================================================
# Spatial split on (x, y) — same protocol as flat / e2e / stagewise
# =====================================================================

def _split_indices_spatial_xy(
    coords: np.ndarray,
    lineage_labels: np.ndarray,
    train_fraction: float,
    val_fraction: float,
    seed: int,
    tile_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile-based group-aware split. `coords` is (N, 2). Tiles are
    bucketed by (x // tile_size, y // tile_size) and assigned wholesale
    to train / val / test, stratified by majority-lineage where
    feasible — the same rule used in pipeline.lib.data_utils for the
    H&E pipelines."""
    test_fraction = 1.0 - train_fraction - val_fraction
    if test_fraction <= 0:
        raise ValueError(
            f"train_fraction + val_fraction must be < 1.0; "
            f"got {train_fraction} + {val_fraction}."
        )

    gx = (coords[:, 0] // tile_size).astype(np.int64)
    gy = (coords[:, 1] // tile_size).astype(np.int64)
    tile_id = np.array([f"tile_{a}_{b}" for a, b in zip(gx, gy)])

    unique_tiles = np.unique(tile_id)
    tile_to_indices = {t: np.where(tile_id == t)[0] for t in unique_tiles}
    tile_majority = np.array([
        Counter(lineage_labels[tile_to_indices[t]].tolist()).most_common(1)[0][0]
        for t in unique_tiles
    ])

    try:
        train_tiles, holdout_tiles = train_test_split(
            unique_tiles,
            train_size=train_fraction,
            stratify=tile_majority,
            random_state=seed,
        )
    except ValueError:
        train_tiles, holdout_tiles = train_test_split(
            unique_tiles,
            train_size=train_fraction,
            random_state=seed,
        )

    holdout_majority = np.array([
        Counter(lineage_labels[tile_to_indices[t]].tolist()).most_common(1)[0][0]
        for t in holdout_tiles
    ])
    val_share_of_holdout = val_fraction / (val_fraction + test_fraction)
    try:
        val_tiles, test_tiles = train_test_split(
            holdout_tiles,
            train_size=val_share_of_holdout,
            stratify=holdout_majority,
            random_state=seed + 1,
        )
    except ValueError:
        val_tiles, test_tiles = train_test_split(
            holdout_tiles,
            train_size=val_share_of_holdout,
            random_state=seed + 1,
        )

    train_set = set(train_tiles.tolist())
    val_set = set(val_tiles.tolist())
    test_set = set(test_tiles.tolist())
    train_idx = np.where(np.isin(tile_id, list(train_set)))[0]
    val_idx = np.where(np.isin(tile_id, list(val_set)))[0]
    test_idx = np.where(np.isin(tile_id, list(test_set)))[0]
    return train_idx, val_idx, test_idx


# =====================================================================
# ROI-holdout split — hold one Janesick ROI as test, spatial-split rest
# into train / val. Stricter generalisation check than spatial-tile alone.
# =====================================================================

def _split_indices_roi_holdout(
    coords: np.ndarray,
    lineage_labels: np.ndarray,
    roi_labels: np.ndarray,
    test_roi: str,
    val_fraction: float,
    seed: int,
    tile_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold one ROI as test; spatial-tile-split the remaining pool into
    train/val. `val_fraction` is the proportion of the (train+val) pool
    used as val (within-pool, not whole-dataset)."""
    available = sorted(set(roi_labels.tolist()))
    if test_roi not in available:
        raise ValueError(
            f"test_roi={test_roi!r} not in dataset. Available: {available}"
        )
    test_idx = np.where(roi_labels == test_roi)[0]
    pool_idx = np.where(roi_labels != test_roi)[0]
    if len(test_idx) == 0:
        raise ValueError(f"test_roi={test_roi!r} has 0 cells.")

    pool_coords = coords[pool_idx]
    pool_lineage = lineage_labels[pool_idx]
    gx = (pool_coords[:, 0] // tile_size).astype(np.int64)
    gy = (pool_coords[:, 1] // tile_size).astype(np.int64)
    tile_id = np.array([f"tile_{a}_{b}" for a, b in zip(gx, gy)])
    unique_tiles = np.unique(tile_id)
    tile_to_indices = {t: np.where(tile_id == t)[0] for t in unique_tiles}
    tile_majority = np.array([
        Counter(pool_lineage[tile_to_indices[t]].tolist()).most_common(1)[0][0]
        for t in unique_tiles
    ])

    try:
        train_tiles, val_tiles = train_test_split(
            unique_tiles,
            train_size=1.0 - val_fraction,
            stratify=tile_majority,
            random_state=seed,
        )
    except ValueError:
        train_tiles, val_tiles = train_test_split(
            unique_tiles, train_size=1.0 - val_fraction, random_state=seed,
        )

    train_set = set(train_tiles.tolist())
    val_set = set(val_tiles.tolist())
    train_local = np.where(np.isin(tile_id, list(train_set)))[0]
    val_local = np.where(np.isin(tile_id, list(val_set)))[0]
    train_idx = pool_idx[train_local]
    val_idx = pool_idx[val_local]
    return train_idx, val_idx, test_idx


# =====================================================================
# Dataset + loaders
# =====================================================================

class GeneDataset(Dataset):
    """In-memory tensor dataset: one row per cell."""

    def __init__(self, gene_matrix: np.ndarray, labels: np.ndarray,
                 indices: Sequence[int]):
        idx = np.asarray(list(indices), dtype=np.int64)
        self.X = torch.from_numpy(np.ascontiguousarray(gene_matrix[idx]))
        self.y = torch.from_numpy(np.ascontiguousarray(labels[idx]).astype(np.int64))

    def __len__(self) -> int:
        return self.y.numel()

    def __getitem__(self, idx: int):
        return self.X[idx], int(self.y[idx])


def build_gene_loaders(
    *,
    metadata_dir: Path,
    variant: str = "marker",
    split_mode: str = "spatial",
    test_roi: Optional[str] = None,
    batch_size: int = 256,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    spatial_tile_size: int = 1024,
    num_workers: int = 0,
    markers: Optional[Sequence[str]] = None,
    log_transform: bool = True,
    standardize: bool = True,
    data_root: Optional[Path] = None,   # kept for backward-compat; ignored
    xenium_dir: Optional[Path] = None,  # kept for backward-compat; ignored
) -> Dict[str, object]:
    """Build (train, val, test) DataLoaders + class-weight tensor.

    `variant`:
      "marker" — use IHC_MARKERS (12 genes). The headline experiment.
      "full"   — use all 33 Fig 4b-d genes (sanity upper bound).

    `split_mode`:
      "spatial"     — 70/15/15 spatial-tile split on (x, y). Default;
                      same protocol as flat / e2e / stagewise.
      "roi-holdout" — hold the ROI named in `test_roi` out as test;
                      spatial-tile-split the remaining cells into
                      train (1 - val_fraction) / val (val_fraction).
                      Used for leave-one-ROI-out CV (run_roi_holdout.py).

    `markers` overrides the variant default.

    Returns a bundle dict with the same keys the previous version used,
    plus `roi_labels` (per-cell ROI_Membership, aligned with `labels`).

    `data_root` and `xenium_dir` are accepted for backward compatibility
    with run_train.py / run_eval.py call sites; they are ignored because
    Plan B reads everything from `metadata_dir/41467_2023_43458_MOESM4_ESM.xlsx`.
    """
    if markers is None:
        if variant == "marker":
            markers = IHC_MARKERS
        elif variant == "full":
            markers = None
        else:
            raise ValueError(f"Unknown variant: {variant}")

    gene_matrix, labels, gene_names, cell_ids, coords, roi_labels = build_gene_data(
        metadata_dir=metadata_dir,
        markers=markers,
        log_transform=log_transform,
        standardize=standardize,
    )

    lineage_labels = np.array(
        [SUBTYPE_TO_LINEAGE_IDX[ALL_SUBTYPES[int(y)]] for y in labels],
        dtype=np.int64,
    )

    if split_mode == "spatial":
        train_idx, val_idx, test_idx = _split_indices_spatial_xy(
            coords=coords,
            lineage_labels=lineage_labels,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed,
            tile_size=spatial_tile_size,
        )
    elif split_mode == "roi-holdout":
        if not test_roi:
            raise ValueError(
                "split_mode='roi-holdout' requires test_roi (one of: "
                f"{sorted(set(roi_labels.tolist()))})"
            )
        train_idx, val_idx, test_idx = _split_indices_roi_holdout(
            coords=coords,
            lineage_labels=lineage_labels,
            roi_labels=roi_labels,
            test_roi=test_roi,
            val_fraction=val_fraction,
            seed=seed,
            tile_size=spatial_tile_size,
        )
    else:
        raise ValueError(f"Unknown split_mode: {split_mode!r} "
                         f"(expected 'spatial' or 'roi-holdout')")

    print(
        f"[gene_baseline] split_mode={split_mode}"
        + (f" test_roi={test_roi}" if split_mode == "roi-holdout" else "")
        + f" -> train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}",
        file=sys.stderr,
    )

    train_ds = GeneDataset(gene_matrix, labels, train_idx)
    val_ds = GeneDataset(gene_matrix, labels, val_idx)
    test_ds = GeneDataset(gene_matrix, labels, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    # sqrt_inverse class weights on TRAIN, normalised so mean weight = 1.
    train_labels = labels[train_idx]
    counts = Counter(train_labels.tolist())
    weights_arr = np.array(
        [1.0 / np.sqrt(max(counts.get(c, 1), 1))
         for c in range(len(ALL_SUBTYPES))],
        dtype=np.float32,
    )
    weights_arr *= len(ALL_SUBTYPES) / weights_arr.sum()

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_weights": torch.from_numpy(weights_arr),
        "class_names": ALL_SUBTYPES,
        "n_genes": gene_matrix.shape[1],
        "gene_names": gene_names,
        "labels": labels,
        "roi_labels": roi_labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "paired_count": len(cell_ids),
        "cell_ids": cell_ids,
        "split_mode": split_mode,
        "test_roi": test_roi,
    }
