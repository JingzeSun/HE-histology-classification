"""Tile-level cell-graph dataset (M3).

Each sample is a TILE — all labelled cells inside a 1024×1024 spatial group.
The graph for a tile has up to N nodes (cells), with kNN edges by centroid
distance. The model then runs the encoder per cell and aggregates with a
graph transformer.

Why tile-level instead of cell-level:
    Soft routing's failure mode is "Mac2 looks like Stromal in isolation".
    A graph layer fixes this by aggregating embeddings of neighbouring
    cells, but graph layers need a graph topology in the batch — that
    means the unit of batching MUST be a tile, not an individual cell.

Memory budget: a tile typically has 50-200 cells. With Virchow2 (632M
params, ~2GB activations per cell at fp16), running all cells through
encoder in one tile would be too expensive. So:
    - Cap each tile at `max_cells_per_tile` (default 96) — random sample
      during training, deterministic top-by-area during eval.
    - Use gradient checkpointing on the encoder (set externally).

Edge construction (training):
    - kNN(k=8) over centroids
    - Edge attributes = [dx_norm, dy_norm, distance_norm, *spatial_5d]
    - Optional edge dropout (10%) at sample time

Output (one tile sample):
    images:      (N, 3, S, S) float
    masks:       (N, 2, S, S) uint8
    morph:       (N, 16) float
    centroids:   (N, 2) float (registered H&E coords)
    edge_index:  (2, E) long  — undirected, both directions stored
    edge_attr:   (E, 8) float — [dx, dy, dist, spatial_5d]
    cell_ids:    (N,) long
    lineage:     (N,) long
    subtype:     (N,) long  (local subtype index inside lineage)
    tile_id:     str
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset

from pipeline.lib import config
from pipeline.lib.data_utils import (
    _collect_samples,
    _split_indices_random,
    _split_indices_spatial,
    extract_cell_id,
    group_id_for_sample,
    load_cell_centers,
)
from pipeline.lib.spatial_features import build_spatial_feature_lookup
from pipeline.cellgraph.data.cell_dataset import build_polygon_lookups
from pipeline.cellgraph.data.mask_builder import (
    DEFAULT_EXT,
    build_cell_and_neighbor_masks,
)
from pipeline.cellgraph.data.morphology import (
    TOTAL_MORPHOLOGY_DIM,
    polygon_features,
    stain_features,
    zero_morphology,
)
from pipeline.cellgraph.data.transforms import CellTransform


# ------------------------------------------------------------
# Tile aggregation
# ------------------------------------------------------------

def _group_samples_by_tile(samples, group_ids) -> Dict[str, List[int]]:
    """tile_id -> list of indices into `samples`."""
    if group_ids is None:
        # Fallback: tile = single cell.
        return {f"single_{i}": [i] for i in range(len(samples))}
    out: Dict[str, List[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        out[gid].append(idx)
    return out


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

class TileGraphDataset(Dataset):
    """One sample = one tile = a small graph of cells with shared neighbourhood."""

    def __init__(
        self,
        samples,                                  # full list (path, lin_idx, sub_idx)
        tile_to_indices: Dict[str, List[int]],
        polygons,
        centroids_by_id,
        knn,
        centroid_id_order,
        poly_feats,
        spatial_feats: Optional[Dict[int, np.ndarray]] = None,
        image_size: int = 224,
        train: bool = False,
        stain_aug: bool = True,
        max_cells_per_tile: int = 96,
        graph_k: int = 8,
        edge_dropout: float = 0.1,
        ext: int = DEFAULT_EXT,
        neighbor_radius_for_mask: float = 80.0,
    ):
        self.samples = samples
        self.tile_ids = sorted(tile_to_indices.keys())
        self.tile_to_indices = tile_to_indices
        self.polygons = polygons
        self.centroids_by_id = centroids_by_id
        self.knn = knn
        self.centroid_id_order = centroid_id_order
        self.poly_feats = poly_feats
        self.spatial_feats = spatial_feats or {}
        self.image_size = int(image_size)
        self.train = bool(train)
        self.max_cells = int(max_cells_per_tile)
        self.graph_k = int(graph_k)
        self.edge_dropout = float(edge_dropout)
        self.ext = int(ext)
        self.neighbor_radius_for_mask = float(neighbor_radius_for_mask)
        self.transform = CellTransform(
            image_size=image_size, train=train, stain_aug=stain_aug,
        )

    def __len__(self):
        return len(self.tile_ids)

    def _select_cell_indices(self, indices: List[int]) -> List[int]:
        """Subsample tile cells to at most `max_cells`. Train: random; eval: keep all
        if it fits, else stratified-by-lineage fallback."""
        if len(indices) <= self.max_cells:
            return indices
        if self.train:
            picks = np.random.choice(len(indices), size=self.max_cells, replace=False)
            return [indices[int(i)] for i in sorted(picks.tolist())]
        # Eval: stratify by lineage to keep representative classes.
        by_lin: Dict[int, List[int]] = defaultdict(list)
        for i in indices:
            by_lin[self.samples[i][1]].append(i)
        budget = self.max_cells
        out: List[int] = []
        for lin_idx, idxs in by_lin.items():
            take = min(len(idxs), max(1, budget // max(1, len(by_lin))))
            out.extend(idxs[:take])
        out = sorted(set(out))[: self.max_cells]
        return out

    def _neighbor_polygons(self, cell_id: int):
        if cell_id not in self.centroids_by_id:
            return []
        centroid = self.centroids_by_id[cell_id].reshape(1, 2)
        idx = self.knn.radius_neighbors(centroid, return_distance=False)[0]
        return [
            self.polygons[int(self.centroid_id_order[i])]
            for i in idx
            if int(self.centroid_id_order[i]) != cell_id
        ]

    def _build_one_cell(self, sample_idx: int):
        path, lin, sub = self.samples[sample_idx]
        cell_id = extract_cell_id(path)
        rgb = np.asarray(Image.open(path).convert("RGB"))
        H, W = rgb.shape[:2]

        if cell_id is None or cell_id not in self.polygons:
            target_mask = np.zeros((H, W), dtype=np.uint8)
            neighbor_mask = np.zeros((H, W), dtype=np.uint8)
            morph = zero_morphology()
            centroid = np.zeros(2, dtype=np.float32)
        else:
            target_poly = self.polygons[cell_id]
            neigh_polys = self._neighbor_polygons(cell_id)
            target_mask, neighbor_mask = build_cell_and_neighbor_masks(
                target_poly, (H, W), neigh_polys, ext=self.ext,
            )
            poly_feat = self.poly_feats.get(cell_id, np.zeros(11, dtype=np.float32))
            stain = stain_features(rgb, target_mask)
            morph = np.concatenate([poly_feat, stain]).astype(np.float32)
            centroid = self.centroids_by_id[cell_id].astype(np.float32)

        image_t, mask_t = self.transform(rgb, [target_mask, neighbor_mask])
        return {
            "image": image_t,
            "mask": mask_t,
            "morph": torch.from_numpy(morph),
            "centroid": torch.from_numpy(centroid),
            "cell_id": int(cell_id or -1),
            "lineage": int(lin),
            "subtype": int(sub),
        }

    def _build_graph(self, centroids: torch.Tensor, cell_ids: torch.Tensor):
        """kNN graph over centroids. Returns (edge_index 2,E ; edge_attr E,8).

        Edge attr = [dx, dy, distance, spatial_5d_average] in *normalised* space.
        Spatial 5-d is averaged from the two endpoints' precomputed spatial
        features; that gives the graph layer a context-aware edge feature
        without doubling its dim.
        """
        N = centroids.size(0)
        if N <= 1:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 8), dtype=torch.float32)
        coords = centroids.numpy()
        k = max(1, min(self.graph_k, N - 1))
        nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
        _dist, idx = nn.kneighbors(coords)
        src_list, dst_list, attr_list = [], [], []
        # Default spatial-5d zero vector if none available.
        zero5 = np.zeros(5, dtype=np.float32)
        for src in range(N):
            for j in range(1, idx.shape[1]):
                dst = int(idx[src, j])
                dy = float(coords[dst, 0] - coords[src, 0])
                dx = float(coords[dst, 1] - coords[src, 1])
                dist = float(np.hypot(dy, dx))
                # Average the 5-d spatial features of the two endpoints.
                src_id = int(cell_ids[src])
                dst_id = int(cell_ids[dst])
                feat_s = self.spatial_feats.get(src_id, zero5)
                feat_d = self.spatial_feats.get(dst_id, zero5)
                avg5 = ((np.asarray(feat_s) + np.asarray(feat_d)) * 0.5).astype(np.float32)
                # Normalise spatial coords roughly by 100 px.
                attr = np.concatenate(
                    [np.array([dx, dy, dist], dtype=np.float32) / 100.0, avg5]
                ).astype(np.float32)
                src_list.append(src); dst_list.append(dst); attr_list.append(attr)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.from_numpy(np.stack(attr_list, axis=0)) if attr_list else \
                    torch.zeros((0, 8), dtype=torch.float32)

        # Edge dropout (training only). Drop entire edges, not just attrs.
        if self.train and self.edge_dropout > 0.0 and edge_index.size(1) > 0:
            mask = torch.rand(edge_index.size(1)) > self.edge_dropout
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]

        return edge_index, edge_attr

    def __getitem__(self, idx: int):
        tile_id = self.tile_ids[idx]
        cell_indices = self._select_cell_indices(self.tile_to_indices[tile_id])

        cells = [self._build_one_cell(i) for i in cell_indices]
        images = torch.stack([c["image"] for c in cells], dim=0)
        masks = torch.stack([c["mask"] for c in cells], dim=0)
        morph = torch.stack([c["morph"] for c in cells], dim=0)
        centroids = torch.stack([c["centroid"] for c in cells], dim=0)
        cell_ids = torch.tensor([c["cell_id"] for c in cells], dtype=torch.long)
        lineage = torch.tensor([c["lineage"] for c in cells], dtype=torch.long)
        subtype = torch.tensor([c["subtype"] for c in cells], dtype=torch.long)

        edge_index, edge_attr = self._build_graph(centroids, cell_ids)
        return {
            "image": images,
            "mask": masks,
            "morph": morph,
            "centroid": centroids,
            "cell_id": cell_ids,
            "lineage": lineage,
            "subtype": subtype,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "tile_id": tile_id,
            "n_cells": int(images.size(0)),
        }


# ------------------------------------------------------------
# Custom collate that batches variable-size graphs
# ------------------------------------------------------------

def collate_tile_graphs(tile_samples):
    """PyG-style collation: concat node features, shift edge indices.

    Returns a dict with batched tensors plus a `batch` (N,) int64 tensor
    mapping each node to its tile index in the batch (PyG convention).
    """
    images, masks, morph, centroids, cell_ids, lineage, subtype = [], [], [], [], [], [], []
    edge_indices, edge_attrs, batch_idx = [], [], []
    tile_ids: List[str] = []
    n_offset = 0
    for b, t in enumerate(tile_samples):
        N = int(t["n_cells"])
        if N == 0:
            continue
        images.append(t["image"])
        masks.append(t["mask"])
        morph.append(t["morph"])
        centroids.append(t["centroid"])
        cell_ids.append(t["cell_id"])
        lineage.append(t["lineage"])
        subtype.append(t["subtype"])
        if t["edge_index"].numel() > 0:
            edge_indices.append(t["edge_index"] + n_offset)
            edge_attrs.append(t["edge_attr"])
        batch_idx.append(torch.full((N,), b, dtype=torch.long))
        tile_ids.append(t["tile_id"])
        n_offset += N

    return {
        "image":      torch.cat(images, dim=0)     if images     else torch.zeros((0, 3, 224, 224)),
        "mask":       torch.cat(masks, dim=0)      if masks      else torch.zeros((0, 2, 224, 224), dtype=torch.uint8),
        "morph":      torch.cat(morph, dim=0)      if morph      else torch.zeros((0, TOTAL_MORPHOLOGY_DIM)),
        "centroid":   torch.cat(centroids, dim=0)  if centroids  else torch.zeros((0, 2)),
        "cell_id":    torch.cat(cell_ids, dim=0)   if cell_ids   else torch.zeros((0,), dtype=torch.long),
        "lineage":    torch.cat(lineage, dim=0)    if lineage    else torch.zeros((0,), dtype=torch.long),
        "subtype":    torch.cat(subtype, dim=0)    if subtype    else torch.zeros((0,), dtype=torch.long),
        "edge_index": torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros((2, 0), dtype=torch.long),
        "edge_attr":  torch.cat(edge_attrs, dim=0)   if edge_attrs   else torch.zeros((0, 8)),
        "batch":      torch.cat(batch_idx, dim=0)  if batch_idx  else torch.zeros((0,), dtype=torch.long),
        "tile_ids":   tile_ids,
    }


# ------------------------------------------------------------
# Loader factory
# ------------------------------------------------------------

def build_tilegraph_loaders(
    batch_size: int = 1,                   # number of TILES per batch
    image_size: int = 224,
    split_mode: str = "spatial",
    metadata_dir: Optional[Path] = None,
    tile_size: int = 1024,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 4,
    train_augment: bool = True,
    stain_aug: bool = True,
    neighbor_radius: float = 80.0,
    max_cells_per_tile: int = 96,
    graph_k: int = 8,
    edge_dropout: float = 0.1,
    include_hybrid: bool = False,
    subset_fraction: float = 1.0,
):
    metadata_dir = Path(metadata_dir) if metadata_dir else (config.PROJECT_ROOT / "Data" / "metadata_code")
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
        # Random split: synthesise one "tile" per cell so the rest of the
        # pipeline still works (no graph context, but trains correctly).
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction, val_fraction, seed,
        )
        centers = load_cell_centers(metadata_dir)
        group_ids = [group_id_for_sample(p, centers, tile_size) for p, _, _ in samples]

    print(
        f"[tilegraph] split={split_mode} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
        f"| unique tiles={len(set(group_ids))}",
        flush=True,
    )

    polygons, centroids_by_id, knn, centroid_id_order, poly_feats = build_polygon_lookups(
        cbr_path, neighbor_radius=neighbor_radius,
    )
    print(f"Building 5-d spatial neighbour features ...", flush=True)
    spatial_feats = build_spatial_feature_lookup(cbr_path)

    def split_dataset(idx_list, train: bool):
        # Create per-split tile_to_indices: only include cells assigned to this split.
        idx_set = set(idx_list)
        local_tile_to_indices: Dict[str, List[int]] = defaultdict(list)
        for i in idx_list:
            gid = group_ids[i]
            local_tile_to_indices[gid].append(i)
        return TileGraphDataset(
            samples=samples,
            tile_to_indices=local_tile_to_indices,
            polygons=polygons,
            centroids_by_id=centroids_by_id,
            knn=knn,
            centroid_id_order=centroid_id_order,
            poly_feats=poly_feats,
            spatial_feats=spatial_feats,
            image_size=image_size,
            train=train and train_augment,
            stain_aug=stain_aug,
            max_cells_per_tile=max_cells_per_tile,
            graph_k=graph_k,
            edge_dropout=edge_dropout if train else 0.0,
            neighbor_radius_for_mask=neighbor_radius,
        )

    train_ds = split_dataset(train_idx, train=True)
    val_ds = split_dataset(val_idx, train=False)
    test_ds = split_dataset(test_idx, train=False)

    def loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=False,
            collate_fn=collate_tile_graphs,
        )

    subtype_counts = [len(config.SUBTYPE_MAP[lin]) for lin in config.LINEAGES]
    return {
        "train": loader(train_ds, True),
        "val": loader(val_ds, False),
        "test": loader(test_ds, False),
        "lineages": config.LINEAGES,
        "subtype_counts": subtype_counts,
        "morphology_dim": TOTAL_MORPHOLOGY_DIM,
    }
