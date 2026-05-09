"""Single-cell dataset for the cellgraph pipeline (M2 baseline).

Each sample emits everything the M2 model needs:
    image:    (3, 224, 224) float32, ImageNet-normalised
    mask:     (2, 224, 224) uint8 — channel 0 = target, channel 1 = neighbors
    morph:    (16,) float32 — polygon (11) + stain (5) features
    centroid: (2,) float32 — registered (y, x) in original H&E coords (for M3 graph)
    cell_id:  int64
    lineage:  int64 (0..2)
    subtype:  int64 — local index inside the lineage (0..K-1)

Reuses the existing 70/15/15 spatial split + folder-scanning logic from
pipeline/lib/data_utils.py so the data partition exactly matches the
v6/v7/Phikon experiments — comparisons stay apples-to-apples.

Train-time augmentation only flips/rotates and stain-jitters; no elastic /
blur (they destroy nuclear shape signal, which is core to immune-vs-stromal
discrimination — see E2E_PLAN_13CLS Step 5).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from pipeline.lib import config
from pipeline.lib.data_utils import (
    _collect_samples,
    _split_indices_random,
    _split_indices_spatial,
    extract_cell_id,
)
from pipeline.cellgraph.data.mask_builder import (
    DEFAULT_EXT,
    build_cell_and_neighbor_masks,
    load_cell_polygons,
)
from pipeline.cellgraph.data.morphology import (
    TOTAL_MORPHOLOGY_DIM,
    polygon_features,
    stain_features,
    zero_morphology,
)
from pipeline.cellgraph.data.transforms import CellTransform


# ------------------------------------------------------------
# Polygon / centroid lookups (built once, shared across splits)
# ------------------------------------------------------------

def build_polygon_lookups(cbr_path: Path, neighbor_radius: float = 80.0):
    """Returns (polygons, centroids_by_id, kNN_index, polygon_features_by_id).

    polygons          : dict cell_id -> (V, 2) [y, x] float32
    centroids_by_id   : dict cell_id -> (2,) [y, x] float32
    kNN_index         : sklearn NearestNeighbors on stacked centroids
    centroid_id_order : np.ndarray of cell_ids matching the kNN row order
    polygon_features_by_id : dict cell_id -> (11,) precomputed polygon features
    """
    polygons = load_cell_polygons(cbr_path)
    centroid_id_order = np.fromiter(polygons.keys(), dtype=np.int64)
    centroids = np.stack(
        [polygons[int(cid)].mean(axis=0) for cid in centroid_id_order], axis=0
    ).astype(np.float32)
    centroids_by_id = {int(cid): centroids[i] for i, cid in enumerate(centroid_id_order)}
    knn = NearestNeighbors(radius=neighbor_radius).fit(centroids)
    poly_feats = {int(cid): polygon_features(polygons[int(cid)]) for cid in centroid_id_order}
    return polygons, centroids_by_id, knn, centroid_id_order, poly_feats


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

class SingleCellDataset(Dataset):
    """Per-cell dataset emitting (image, mask, morph, centroid, cell_id, lin, sub).

    All cell-level lookups (polygon, centroid, neighbors) are PRE-BUILT and
    passed in; this class is pure I/O + augmentation per __getitem__.
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int, int]],
        polygons: Dict[int, np.ndarray],
        centroids_by_id: Dict[int, np.ndarray],
        knn,
        centroid_id_order: np.ndarray,
        poly_feats: Dict[int, np.ndarray],
        image_size: int = 224,
        train: bool = False,
        stain_aug: bool = True,
        neighbor_radius: float = 80.0,
        ext: int = DEFAULT_EXT,
    ):
        self.samples = samples
        self.polygons = polygons
        self.centroids_by_id = centroids_by_id
        self.knn = knn
        self.centroid_id_order = centroid_id_order
        self.poly_feats = poly_feats
        self.image_size = int(image_size)
        self.neighbor_radius = float(neighbor_radius)
        self.ext = int(ext)
        self.transform = CellTransform(
            image_size=image_size, train=train, stain_aug=stain_aug,
        )

    def __len__(self):
        return len(self.samples)

    def _neighbor_polygons(self, cell_id: int):
        if cell_id not in self.centroids_by_id:
            return []
        centroid = self.centroids_by_id[cell_id].reshape(1, 2)
        idx = self.knn.radius_neighbors(centroid, return_distance=False)[0]
        out = []
        for i in idx:
            other_id = int(self.centroid_id_order[i])
            if other_id == cell_id:
                continue
            out.append(self.polygons[other_id])
        return out

    def __getitem__(self, idx: int):
        image_path, lineage_label, subtype_label = self.samples[idx]
        cell_id = extract_cell_id(image_path)

        # Load PNG (variable size).
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        H, W = rgb.shape[:2]

        # Build masks at native PNG resolution.
        if cell_id is None or cell_id not in self.polygons:
            target_mask = np.zeros((H, W), dtype=np.uint8)
            neighbor_mask = np.zeros((H, W), dtype=np.uint8)
            morph = zero_morphology()
            centroid = np.zeros(2, dtype=np.float32)
        else:
            target_poly = self.polygons[cell_id]
            neighbor_polys = self._neighbor_polygons(cell_id)
            target_mask, neighbor_mask = build_cell_and_neighbor_masks(
                target_poly, (H, W), neighbor_polys, ext=self.ext,
            )
            poly_feat = self.poly_feats.get(cell_id, np.zeros(11, dtype=np.float32))
            stain = stain_features(rgb, target_mask)
            morph = np.concatenate([poly_feat, stain]).astype(np.float32)
            centroid = self.centroids_by_id[cell_id].astype(np.float32)

        image_tensor, mask_tensor = self.transform(rgb, [target_mask, neighbor_mask])

        return {
            "image": image_tensor,                                # (3, S, S) float32
            "mask": mask_tensor,                                   # (2, S, S) uint8
            "morph": torch.from_numpy(morph),                      # (16,) float32
            "centroid": torch.from_numpy(centroid),                # (2,) float32
            "cell_id": torch.tensor(int(cell_id or -1), dtype=torch.int64),
            "lineage": torch.tensor(int(lineage_label), dtype=torch.int64),
            "subtype": torch.tensor(int(subtype_label), dtype=torch.int64),
        }


# ------------------------------------------------------------
# Loader factory
# ------------------------------------------------------------

def _resolve_metadata_dir(metadata_dir: Optional[Path]) -> Path:
    return Path(metadata_dir) if metadata_dir else (config.PROJECT_ROOT / "Data" / "metadata_code")


def _flat_class_names():
    out = []
    for lin in config.LINEAGES:
        out.extend(config.SUBTYPE_MAP[lin])
    return out


def _flat_index_for_sample(lineage_idx: int, subtype_local: int) -> int:
    offset = 0
    for i in range(int(lineage_idx)):
        offset += len(config.SUBTYPE_MAP[config.LINEAGES[i]])
    return offset + int(subtype_local)


def _build_sampler_weights(
    samples_train,
    sampler_boosts: Optional[dict] = None,
):
    """Return a sample-level weight list for WeightedRandomSampler, or None.

    sampler_boosts: dict mapping flat class name (e.g. 'Macrophages_2') -> float
    boost factor. Missing classes get 1.0. If all are 1.0 (or dict empty),
    we return None (sampler disabled).
    """
    if not sampler_boosts:
        return None
    if all(abs(v - 1.0) < 1e-6 for v in sampler_boosts.values()):
        return None
    flat_names = _flat_class_names()
    weights = []
    for _path, lin_idx, sub_local in samples_train:
        flat = _flat_index_for_sample(lin_idx, sub_local)
        weights.append(float(sampler_boosts.get(flat_names[flat], 1.0)))
    return weights


def build_singlecell_loaders(
    batch_size: int = 32,
    image_size: int = 224,
    split_mode: str = "spatial",
    metadata_dir: Optional[Path] = None,
    tile_size: int = 1024,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 8,
    train_augment: bool = True,
    stain_aug: bool = True,
    neighbor_radius: float = 80.0,
    include_hybrid: bool = False,
    subset_fraction: float = 1.0,
    sampler_boosts: Optional[dict] = None,
):
    """Build train/val/test DataLoaders for the cellgraph M2 baseline.

    Reuses pipeline.lib.data_utils' folder collection + 70/15/15 spatial split
    so train/val/test partition matches existing experiments exactly.
    """
    metadata_dir = _resolve_metadata_dir(metadata_dir)
    cbr_path = metadata_dir / "cbr.csv"
    if not cbr_path.exists():
        raise FileNotFoundError(f"cbr.csv not found at {cbr_path}")

    samples = _collect_samples(config.DATA_ROOT, include_hybrid=include_hybrid)
    if subset_fraction < 1.0:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(samples), size=int(len(samples) * subset_fraction), replace=False)
        samples = [samples[i] for i in sorted(keep.tolist())]

    if split_mode == "spatial":
        train_idx, val_idx, test_idx, group_ids = _split_indices_spatial(
            samples, train_fraction, val_fraction, seed, metadata_dir, tile_size,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction, val_fraction, seed,
        )
        group_ids = None
    print(
        f"[cellgraph] split={split_mode} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
        flush=True,
    )

    polygons, centroids_by_id, knn, centroid_id_order, poly_feats = build_polygon_lookups(
        cbr_path, neighbor_radius=neighbor_radius,
    )

    def make_dataset(idx_list, train: bool):
        chosen = [samples[i] for i in idx_list]
        return SingleCellDataset(
            samples=chosen,
            polygons=polygons,
            centroids_by_id=centroids_by_id,
            knn=knn,
            centroid_id_order=centroid_id_order,
            poly_feats=poly_feats,
            image_size=image_size,
            train=train and train_augment,
            stain_aug=stain_aug,
            neighbor_radius=neighbor_radius,
        )

    train_ds = make_dataset(train_idx, train=True)
    val_ds = make_dataset(val_idx, train=False)
    test_ds = make_dataset(test_idx, train=False)

    train_sample_list = [samples[i] for i in train_idx]
    sample_weights = _build_sampler_weights(train_sample_list, sampler_boosts)
    train_sampler = None
    if sample_weights is not None:
        train_sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(sample_weights), replacement=True,
        )
        print(f"[cellgraph] WeightedRandomSampler enabled: "
              f"{sum(1 for w in sample_weights if w != 1.0)}/{len(sample_weights)} "
              f"samples have non-default boost (max boost={max(sample_weights):.2f}).",
              flush=True)

    def loader(ds, shuffle, sampler=None):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=False,
        )

    subtype_counts = [len(config.SUBTYPE_MAP[lin]) for lin in config.LINEAGES]
    return {
        "train": loader(train_ds, True, sampler=train_sampler),
        "val": loader(val_ds, False),
        "test": loader(test_ds, False),
        "lineages": config.LINEAGES,
        "subtype_counts": subtype_counts,
        "morphology_dim": TOTAL_MORPHOLOGY_DIM,
        # M3 will use these to aggregate cells into tile-level graphs without
        # rerunning the spatial split.
        "group_ids": group_ids,
        "samples_train": [samples[i] for i in train_idx],
        "samples_val": [samples[i] for i in val_idx],
        "samples_test": [samples[i] for i in test_idx],
    }
