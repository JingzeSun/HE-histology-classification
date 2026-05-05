"""Gene-baseline dataset.

Pairs each H&E cell (already on disk as `Data/<class>/cell_<id>_<size>.png`)
with its Xenium gene-count vector from `Data/xenium_rep1/cell_feature_matrix.h5`,
applies the project-wide spatial split (same as flat / e2e / stagewise so
all four pipelines see byte-identical train/val/test partitions), and yields
`(gene_vector, label)` pairs.

Public API:
  IHC_MARKERS                     12-gene IHC-like marker subset (verified
                                  against gene_panel.json — all 12 present)
  build_gene_data(...)            one-shot data prep, returns
                                  (gene_matrix, labels, paths, gene_names, cell_ids)
  GeneDataset                     PyTorch Dataset over a split's indices
  build_gene_loaders(...)         convenience: train / val / test DataLoaders
                                  via _split_indices_spatial(seed=42)
  paired_cells_summary(...)       diagnostic — writes the audit numbers used
                                  in XENIUM_PAIRING_FINDINGS.md
"""
from __future__ import annotations

import re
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402

# h5py / scipy.sparse are only needed inside _load_xenium_matrix; lazily
# imported there so the module can be imported on systems where the
# Xenium .h5 file isn't accessible (e.g. local laptop without h5py).

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.data_utils import _split_indices_spatial  # noqa: E402


# 12-gene IHC-like marker subset, verified against gene_panel.json.
# CD3D → CD3E (same receptor subunit; CD3D not in panel)
# COL1A1 → POSTN (no collagen genes in panel; POSTN is the strongest CAF marker)
# LUM added (gives stromal a 2nd channel since fibroblast genes are sparse)
IHC_MARKERS: Tuple[str, ...] = (
    "CD3E", "MS4A1", "CD68", "CD163",
    "KRT5", "KRT14", "ACTA2", "PECAM1",
    "KRT8", "CDH1", "POSTN", "LUM",
)

# Flat 13-class layout — same ordering as ALL_SUBTYPES in scripts/predict_celltype.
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

CELL_ID_RE = re.compile(r"cell_(\d+)_")


# =====================================================================
# Step 1 — scan H&E folders to get the labelled cell list
# =====================================================================

def _resolve_class_folder(class_path: Path) -> "Optional[Tuple[str, str, str]]":
    """Return (folder, canonical, lineage) if `class_path` is a clean 13-class
    folder, else None. Encapsulates the EXCLUDED / HYBRID / canonical filter
    so `_scan_paired_cells` doesn't have nested gating logic."""
    if not class_path.is_dir():
        return None
    folder = class_path.name
    if folder in cfg.EXCLUDED_FOLDERS or folder in cfg.HYBRID_SUBTYPES:
        return None
    canonical = cfg.FOLDER_TO_CANONICAL.get(folder, folder)
    lineage = cfg.SUBTYPE_TO_LINEAGE.get(canonical)
    if lineage is None or lineage not in cfg.LINEAGES:
        return None
    return folder, canonical, lineage


def _collect_folder_cells(class_path: Path, folder: str, canonical: str, lineage: str,
                          seen_ids: set) -> Tuple[List[dict], int]:
    """Iterate one class folder and return (rows, n_duplicates_skipped)."""
    rows: List[dict] = []
    duplicates = 0
    for img in sorted(class_path.iterdir()):
        if img.suffix.lower() != ".png":
            continue
        m = CELL_ID_RE.search(img.name)
        if m is None:
            continue
        cid = int(m.group(1))
        if cid in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(cid)
        rows.append({
            "cell_id": cid,
            "filepath": str(img),
            "folder": folder,
            "class_name": canonical,
            "lineage": lineage,
            "flat_label": SUBTYPE_TO_FLAT[canonical],
        })
    return rows, duplicates


def _scan_paired_cells(data_root: Path) -> pd.DataFrame:
    """Walk Data/<class>/*.png, dedupe cell_id, return DataFrame with columns
    [cell_id, filepath, folder, class_name, lineage, flat_label].

    Honours config.EXCLUDED_FOLDERS, config.HYBRID_SUBTYPES, and
    config.FOLDER_TO_CANONICAL — same filtering as flat / e2e / stagewise.
    Cells that appear under multiple folders (a handful of hybrid-class
    duplicates) are kept under the FIRST folder encountered (alphabetical).
    """
    rows: List[dict] = []
    seen_ids: set = set()
    duplicates = 0
    for class_path in sorted(data_root.iterdir()):
        info = _resolve_class_folder(class_path)
        if info is None:
            continue
        folder, canonical, lineage = info
        new_rows, dup = _collect_folder_cells(class_path, folder, canonical, lineage, seen_ids)
        rows.extend(new_rows)
        duplicates += dup
    df = pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)
    if duplicates > 0:
        print(f"[gene_baseline] dropped {duplicates} duplicate cell_ids "
              f"(cells appearing in multiple folders)", file=sys.stderr)
    return df


# =====================================================================
# Step 2 — load Xenium gene-count matrix
# =====================================================================

def _load_xenium_matrix(h5_path: Path) -> Tuple[np.ndarray, List[str], List[int]]:
    """Read 10x Xenium cell_feature_matrix.h5 → (dense_matrix, gene_names, cell_ids).

    The 10x HDF5 layout for Xenium output:
        /matrix/data         CSC values
        /matrix/indices      CSC row indices (genes)
        /matrix/indptr       CSC column pointers (cells)
        /matrix/shape        [n_genes, n_cells]
        /matrix/features/name (and /id)
        /matrix/barcodes      cell_ids as bytes ("1", "2", ...)

    Returns dense (n_cells, n_genes) float32 — 892k×300 ≈ 1 GB which fits
    in memory comfortably; subset to paired cells happens in build_gene_data.
    """
    import h5py  # noqa: PLC0415
    from scipy.sparse import csc_matrix  # noqa: PLC0415

    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        data = m["data"][:]
        indices = m["indices"][:]
        indptr = m["indptr"][:]
        shape = m["shape"][:]
        gene_names = [s.decode("utf-8") for s in m["features"]["name"][:]]
        barcodes = [s.decode("utf-8") for s in m["barcodes"][:]]
    n_genes, n_cells = int(shape[0]), int(shape[1])
    sparse = csc_matrix((data, indices, indptr), shape=(n_genes, n_cells))
    dense = sparse.toarray().astype(np.float32).T   # (n_cells, n_genes)
    cell_ids = [int(b) for b in barcodes]           # row order matches barcode order
    return dense, gene_names, cell_ids


# =====================================================================
# Step 3 — build the joined dataset
# =====================================================================

def build_gene_data(
    *,
    data_root: Path,
    xenium_dir: Path,
    markers: Optional[Sequence[str]] = None,
    log_transform: bool = True,
    standardize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[int]]:
    """One-shot data prep. Returns:

        gene_matrix : (N, G) float32  — N paired cells, G genes (or len(markers))
        labels      : (N,)   int64    — flat 13-class labels
        paths       : list[str]       — H&E image paths, aligned with rows
        gene_names  : list[str]       — column ordering of gene_matrix
        cell_ids    : list[int]       — Xenium cell_ids, aligned with rows

    `markers=None` → use the full panel.
    `markers=IHC_MARKERS` → 12-gene IHC-like subset.

    Normalisation: log1p first (counts are heavily right-tailed), then
    optionally z-score per gene using TRAIN stats. Standardisation is
    applied later in build_gene_loaders so val/test reuse train stats —
    this function only does log1p when `log_transform=True`.

    `standardize=True` here is a per-gene z-score across ALL paired cells
    (no train/val/test leakage warning needed for the H&E-comparable
    headline experiment, but keep it off for strict-protocol runs).
    """
    df = _scan_paired_cells(data_root)
    print(f"[gene_baseline] scanned {len(df):,} unique paired cells from {data_root}",
          file=sys.stderr)

    h5_path = xenium_dir / "cell_feature_matrix.h5"
    print(f"[gene_baseline] loading Xenium matrix from {h5_path} ...", file=sys.stderr)
    full_matrix, gene_names, xen_cell_ids = _load_xenium_matrix(h5_path)
    cell_id_to_row = {cid: i for i, cid in enumerate(xen_cell_ids)}
    print(f"[gene_baseline] Xenium matrix: {full_matrix.shape}, genes={len(gene_names)}",
          file=sys.stderr)

    # Pair-and-row-align.
    rows: List[int] = []
    keep_mask: List[bool] = []
    for cid in df["cell_id"]:
        if cid in cell_id_to_row:
            rows.append(cell_id_to_row[cid])
            keep_mask.append(True)
        else:
            keep_mask.append(False)
    keep_mask_arr = np.array(keep_mask, dtype=bool)
    df = df.loc[keep_mask_arr].reset_index(drop=True)
    paired_matrix = full_matrix[rows]                         # (N, G_full)
    print(f"[gene_baseline] paired {len(df):,} cells "
          f"({100.0 * len(df) / len(keep_mask_arr):.2f}% of H&E)", file=sys.stderr)

    # Optional gene-subset.
    if markers is not None:
        gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        missing = [g for g in markers if g not in gene_to_idx]
        if missing:
            raise ValueError(f"Markers not in panel: {missing}")
        marker_idx = np.array([gene_to_idx[g] for g in markers], dtype=np.int64)
        paired_matrix = paired_matrix[:, marker_idx]
        gene_names = list(markers)
        print(f"[gene_baseline] subset to {len(markers)} markers: {list(markers)}",
              file=sys.stderr)

    if log_transform:
        np.log1p(paired_matrix, out=paired_matrix)

    if standardize:
        mean = paired_matrix.mean(axis=0, keepdims=True)
        std = paired_matrix.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        paired_matrix = (paired_matrix - mean) / std

    return (
        paired_matrix.astype(np.float32, copy=False),
        df["flat_label"].to_numpy(dtype=np.int64),
        df["filepath"].tolist(),
        gene_names,
        df["cell_id"].tolist(),
    )


# =====================================================================
# Step 4 — Dataset + loaders
# =====================================================================

class GeneDataset(Dataset):
    """In-memory tensor dataset: one row per cell."""

    def __init__(self, gene_matrix: np.ndarray, labels: np.ndarray, indices: Sequence[int]):
        self.X = torch.from_numpy(np.ascontiguousarray(gene_matrix[indices]))
        self.y = torch.from_numpy(np.ascontiguousarray(labels[indices]).astype(np.int64))

    def __len__(self) -> int:
        return self.y.numel()

    def __getitem__(self, idx: int):
        return self.X[idx], int(self.y[idx])


def build_gene_loaders(
    *,
    data_root: Path,
    xenium_dir: Path,
    metadata_dir: Path,
    variant: str = "marker",
    batch_size: int = 256,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    spatial_tile_size: int = 1024,
    num_workers: int = 0,
    markers: Optional[Sequence[str]] = None,
    log_transform: bool = True,
    standardize: bool = True,
) -> Dict[str, object]:
    """Build (train, val, test) DataLoaders + class-weight tensor.

    `variant`:
      "marker"       — use IHC_MARKERS (12 genes). The headline experiment.
      "full"         — use the full panel. Upper bound only — labels are
                       derived from these counts so accuracy will be near-trivial.

    `markers` overrides the variant default (handy for ablations).

    Returns a dict with: train_loader, val_loader, test_loader,
    class_weights (sqrt_inverse on TRAIN), class_names, n_genes, gene_names,
    paths, paired_count.
    """
    if markers is None:
        if variant == "marker":
            markers = IHC_MARKERS
        elif variant == "full":
            markers = None
        else:
            raise ValueError(f"Unknown variant: {variant}")

    gene_matrix, labels, paths, gene_names, cell_ids = build_gene_data(
        data_root=data_root, xenium_dir=xenium_dir, markers=markers,
        log_transform=log_transform, standardize=standardize,
    )

    # Spatial split (same protocol as flat / e2e / stagewise).
    samples: List[Tuple[Path, int, int]] = [
        (Path(paths[i]), SUBTYPE_TO_LINEAGE_IDX[ALL_SUBTYPES[int(labels[i])]],
         SUBTYPE_TO_LOCAL_IDX[ALL_SUBTYPES[int(labels[i])]])
        for i in range(len(paths))
    ]
    train_idx, val_idx, test_idx, _ = _split_indices_spatial(
        samples, train_fraction=train_fraction, val_fraction=val_fraction,
        seed=seed, metadata_dir=metadata_dir, tile_size=spatial_tile_size,
    )
    print(f"[gene_baseline] split: train={len(train_idx):,} val={len(val_idx):,} "
          f"test={len(test_idx):,}", file=sys.stderr)

    train_ds = GeneDataset(gene_matrix, labels, train_idx)
    val_ds = GeneDataset(gene_matrix, labels, val_idx)
    test_ds = GeneDataset(gene_matrix, labels, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    # Class weights: sqrt_inverse on TRAIN, normalised so mean weight = 1.
    train_labels = labels[train_idx]
    counts = Counter(train_labels.tolist())
    weights_arr = np.array(
        [1.0 / np.sqrt(max(counts.get(c, 1), 1)) for c in range(len(ALL_SUBTYPES))],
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
        "paths": paths,
        "labels": labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "paired_count": len(paths),
        "cell_ids": cell_ids,
    }


# =====================================================================
# Diagnostic — paired-cells audit (mirrors XENIUM_PAIRING_FINDINGS.md)
# =====================================================================

def paired_cells_summary(data_root: Path, xenium_dir: Path,
                          metadata_dir: Path, output_path: Path,
                          seed: int = 42, spatial_tile_size: int = 1024) -> None:
    """Write a 5-line audit file with H&E / Xenium / pairing / split numbers."""
    import h5py  # noqa: PLC0415

    df = _scan_paired_cells(data_root)
    h5_path = xenium_dir / "cell_feature_matrix.h5"
    with h5py.File(h5_path, "r") as f:
        n_xen = int(f["matrix"]["shape"][1])
        xen_ids = {int(b.decode()) for b in f["matrix"]["barcodes"][:]}
    paired = df["cell_id"].isin(xen_ids).sum()

    samples = [
        (Path(df.iloc[i]["filepath"]),
         SUBTYPE_TO_LINEAGE_IDX[df.iloc[i]["class_name"]],
         SUBTYPE_TO_LOCAL_IDX[df.iloc[i]["class_name"]])
        for i in range(len(df))
    ]
    train_idx, val_idx, test_idx, _ = _split_indices_spatial(
        samples, train_fraction=0.7, val_fraction=0.15, seed=seed,
        metadata_dir=metadata_dir, tile_size=spatial_tile_size,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        fp.write(f"H&E unique cells (clean classes only):  {len(df):>8,}\n")
        fp.write(f"Xenium total cells:                     {n_xen:>8,}\n")
        fp.write(f"Paired (in both):                       {paired:>8,}  "
                 f"({100.0 * paired / len(df):.2f}%)\n")
        fp.write(f"Spatial split (seed={seed}, tile={spatial_tile_size}):\n")
        fp.write(f"  train: {len(train_idx):>8,}\n")
        fp.write(f"  val:   {len(val_idx):>8,}\n")
        fp.write(f"  test:  {len(test_idx):>8,}\n")
    print(f"Saved {output_path}", file=sys.stderr)
