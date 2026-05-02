"""Spatial neighbor features computed from cell coordinates (cbr.csv).

For each cell, produces a label-free feature vector that captures local
microenvironment structure. This is critical for distinguishing
morphologically similar cell types (Immune vs Stromal) where context matters:
Immune cells tend to cluster in tight infiltrates, while Stromal cells form
elongated chains along extracellular matrix.

Feature vector (5 dims, all label-free to avoid leakage):
    [0] local_density           : #cells within radius r (default 100 px)
    [1] knn_mean_dist           : mean distance to k nearest neighbors (default k=10)
    [2] knn_std_dist            : std distance to k nearest neighbors
    [3] neighborhood_eccentricity: PCA aspect ratio of k-NN positions
                                   (1.0 = isotropic cluster, >>1 = elongated chain)
    [4] knn_max_dist            : radius needed to enclose k nearest neighbors

These are all computable from coordinates alone, no class labels needed,
so they can be applied identically to train and val sets.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

SPATIAL_FEATURE_DIM = 5


def _load_all_cell_centroids(cbr_path: Path):
    """Load cbr.csv and compute centroid (mean of boundary points) per cell_id.

    cbr.csv has multiple rows per cell (boundary points). We average them.
    Returns: (cell_ids: np.ndarray (N,), centroids: np.ndarray (N, 2))
    """
    accum_x: dict = defaultdict(list)
    accum_y: dict = defaultdict(list)
    with cbr_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                cid = int(float(row["index"]))
                x = float(row["axis-0"])
                y = float(row["axis-1"])
            except (ValueError, KeyError, TypeError):
                continue
            accum_x[cid].append(x)
            accum_y[cid].append(y)

    cell_ids = np.array(sorted(accum_x.keys()), dtype=np.int64)
    centroids = np.zeros((len(cell_ids), 2), dtype=np.float32)
    for i, cid in enumerate(cell_ids):
        centroids[i, 0] = np.mean(accum_x[cid])
        centroids[i, 1] = np.mean(accum_y[cid])
    return cell_ids, centroids


def _neighborhood_eccentricity(neighbor_offsets: np.ndarray) -> float:
    """Aspect ratio of k-NN positions via covariance eigendecomposition.

    Isotropic cluster (immune infiltrate) → ratio ≈ 1.0
    Elongated chain (stromal along fibres) → ratio > 1.0 (often 2-5)
    """
    if neighbor_offsets.shape[0] < 2:
        return 1.0
    cov = np.cov(neighbor_offsets.T)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    return float(np.sqrt(eigvals[-1] / eigvals[0]))


def build_spatial_feature_lookup(cbr_path: Path, k: int = 10, radius: float = 100.0):
    """Pre-compute spatial features for all cells in the dataset.

    Returns: dict mapping cell_id (int) → np.ndarray of shape (SPATIAL_FEATURE_DIM,)
    """
    print(f"Loading cell centroids from {cbr_path}...", flush=True)
    cell_ids, centroids = _load_all_cell_centroids(cbr_path)
    n = len(cell_ids)
    print(f"  Loaded {n} unique cells. Computing kNN (k={k}, radius={radius})...", flush=True)

    # +1 because the cell itself is its own nearest neighbor (distance 0)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(centroids)
    distances, indices = nn.kneighbors(centroids)
    # Drop self-match (column 0 always has distance 0)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # Local density: count of cells within radius (excluding self)
    rng_neighbors = nn.radius_neighbors(centroids, radius=radius, return_distance=False)
    local_density = np.array([len(arr) - 1 for arr in rng_neighbors], dtype=np.float32)

    knn_mean = distances.mean(axis=1).astype(np.float32)
    knn_std = distances.std(axis=1).astype(np.float32)
    knn_max = distances.max(axis=1).astype(np.float32)

    # Eccentricity per cell
    ecc = np.zeros(n, dtype=np.float32)
    for i in range(n):
        offsets = centroids[indices[i]] - centroids[i]
        ecc[i] = _neighborhood_eccentricity(offsets)

    # Standardise to roughly zero mean / unit std for stable concat with deep features.
    # Use robust scaling (median/IQR) to reduce outlier influence.
    feats = np.stack([local_density, knn_mean, knn_std, ecc, knn_max], axis=1)
    medians = np.median(feats, axis=0)
    iqrs = np.percentile(feats, 75, axis=0) - np.percentile(feats, 25, axis=0)
    iqrs = np.where(iqrs < 1e-6, 1.0, iqrs)
    feats = (feats - medians) / iqrs

    lookup = {int(cid): feats[i] for i, cid in enumerate(cell_ids)}
    print(f"  Computed spatial features for {n} cells. "
          f"Feature stats: mean≈{feats.mean(axis=0).round(2)} "
          f"std≈{feats.std(axis=0).round(2)}", flush=True)
    return lookup


def zero_features() -> np.ndarray:
    """Default feature vector when a cell has no cbr.csv match (e.g. if metadata is missing)."""
    return np.zeros(SPATIAL_FEATURE_DIM, dtype=np.float32)
