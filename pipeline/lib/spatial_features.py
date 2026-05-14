"""Spatial and morphology features from cell coordinates (cbr.csv).

cbr.csv contains 13 boundary vertices per cell. This module exposes two
independent label-free feature lookups:

1. `build_spatial_feature_lookup` — 5-dim NEIGHBOR features (microenvironment context)
2. `build_shape_feature_lookup`   — 7-dim PER-CELL MORPHOLOGY features (computed from
   the 13 vertices of each individual cell — same data, different aggregation)

Both can be enabled independently or combined; the model concatenates them.

NEIGHBOR features (5 dims, from kNN over cell centroids):
    [0] local_density           : #cells within radius r
    [1] knn_mean_dist           : mean distance to k nearest neighbors
    [2] knn_std_dist            : std distance to k nearest neighbors
    [3] neighborhood_eccentricity: PCA aspect ratio of k-NN positions
                                   (1.0 = isotropic cluster, >>1 = elongated chain)
    [4] knn_max_dist            : radius needed to enclose k nearest neighbors

MORPHOLOGY features (7 dims, from each cell's own 13 vertices):
    [0] area                    : polygon area via shoelace formula
    [1] perimeter               : sum of edge lengths
    [2] circularity             : 4π·area / perimeter²    (1.0 = perfect circle, ↓ for elongated)
    [3] eccentricity            : √(1 − λ₂/λ₁) of vertex covariance
                                  (0 = circular, →1 = elongated line)
    [4] major_axis_length       : 2·√λ₁ (longest extent through cell)
    [5] minor_axis_length       : 2·√λ₂ (perpendicular extent)
    [6] aspect_ratio            : major / minor

These directly target the Immune-vs-Stromal failure mode identified in
Section 44: Stromal cells have elongated nuclei (high eccentricity, low
circularity, high aspect_ratio) while Immune cells have round compact
nuclei (low eccentricity, high circularity).
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

SPATIAL_FEATURE_DIM = 5
SHAPE_FEATURE_DIM = 7
COMBINED_FEATURE_DIM = SPATIAL_FEATURE_DIM + SHAPE_FEATURE_DIM


# ------------------------------------------------------------
# Vertex Loading
# ------------------------------------------------------------

def _load_all_cell_vertices(cbr_path: Path):
    """Load cbr.csv preserving all boundary vertices per cell.

    Returns:
        cell_ids: np.ndarray (N,) — sorted unique cell ids
        centroids: np.ndarray (N, 2) — mean of vertices per cell
        vertices_per_cell: list of length N, each entry is np.ndarray (V_i, 2)
                            where V_i is the number of boundary vertices for that cell
                            (typically 13)
    """
    accum: dict = defaultdict(list)
    with cbr_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                cid = int(float(row["index"]))
                x = float(row["axis-0"])
                y = float(row["axis-1"])
            except (ValueError, KeyError, TypeError):
                continue
            accum[cid].append((x, y))

    cell_ids = np.array(sorted(accum.keys()), dtype=np.int64)
    centroids = np.zeros((len(cell_ids), 2), dtype=np.float32)
    vertices_per_cell = []
    for i, cid in enumerate(cell_ids):
        verts = np.asarray(accum[cid], dtype=np.float32)
        vertices_per_cell.append(verts)
        centroids[i] = verts.mean(axis=0)
    return cell_ids, centroids, vertices_per_cell


def _load_all_cell_centroids(cbr_path: Path):
    """Backwards-compatible thin wrapper used by older callers."""
    cell_ids, centroids, _ = _load_all_cell_vertices(cbr_path)
    return cell_ids, centroids


# ------------------------------------------------------------
# Neighborhood Features
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Default Feature Vectors
# ------------------------------------------------------------

def zero_features() -> np.ndarray:
    """Default feature vector when a cell has no cbr.csv match (e.g. if metadata is missing)."""
    return np.zeros(SPATIAL_FEATURE_DIM, dtype=np.float32)


def zero_shape_features() -> np.ndarray:
    """Default shape feature vector when a cell has no cbr.csv match."""
    return np.zeros(SHAPE_FEATURE_DIM, dtype=np.float32)


# ------------------------------------------------------------
# Shape Geometry
# ------------------------------------------------------------

def _polygon_area(verts: np.ndarray) -> float:
    """Shoelace formula. verts: (V, 2)."""
    if verts.shape[0] < 3:
        return 0.0
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_perimeter(verts: np.ndarray) -> float:
    """Sum of edge lengths (closed polygon). verts: (V, 2)."""
    if verts.shape[0] < 2:
        return 0.0
    diffs = np.roll(verts, -1, axis=0) - verts
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _shape_features_for_cell(verts: np.ndarray) -> np.ndarray:
    """Compute 7 shape features from a cell's boundary vertices.

    verts: (V, 2) — typically V=13 for this dataset.
    Returns: np.ndarray (SHAPE_FEATURE_DIM,) in raw (un-standardised) units.
    """
    if verts.shape[0] < 3:
        return np.zeros(SHAPE_FEATURE_DIM, dtype=np.float32)

    area = _polygon_area(verts)
    perim = _polygon_perimeter(verts)
    circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-6 else 0.0

    # PCA on vertex offsets from centroid
    centroid = verts.mean(axis=0)
    offsets = verts - centroid
    cov = np.cov(offsets.T)
    eigvals = np.linalg.eigvalsh(cov)  # ascending
    eigvals = np.maximum(eigvals, 1e-6)
    lam_max = float(eigvals[-1])
    lam_min = float(eigvals[0])
    eccentricity = float(np.sqrt(1.0 - lam_min / lam_max))
    major = 2.0 * float(np.sqrt(lam_max))
    minor = 2.0 * float(np.sqrt(lam_min))
    aspect = major / max(minor, 1e-6)

    return np.array([area, perim, circularity, eccentricity, major, minor, aspect],
                    dtype=np.float32)


# ------------------------------------------------------------
# Shape Feature Lookup
# ------------------------------------------------------------

def build_shape_feature_lookup(cbr_path: Path):
    """Compute per-cell morphology features from boundary vertices.

    Returns: dict mapping cell_id (int) → np.ndarray of shape (SHAPE_FEATURE_DIM,)
    Features are robust-scaled (median/IQR) for stable concat with deep features.
    """
    print(f"Loading cell vertices for shape features from {cbr_path}...", flush=True)
    cell_ids, _, vertices_per_cell = _load_all_cell_vertices(cbr_path)
    n = len(cell_ids)
    print(f"  Loaded {n} cells. Computing per-cell morphology features...", flush=True)

    feats = np.zeros((n, SHAPE_FEATURE_DIM), dtype=np.float32)
    for i, verts in enumerate(vertices_per_cell):
        feats[i] = _shape_features_for_cell(verts)

    # Robust scaling per feature dim
    medians = np.median(feats, axis=0)
    iqrs = np.percentile(feats, 75, axis=0) - np.percentile(feats, 25, axis=0)
    iqrs = np.where(iqrs < 1e-6, 1.0, iqrs)
    feats = (feats - medians) / iqrs

    lookup = {int(cid): feats[i] for i, cid in enumerate(cell_ids)}
    print(f"  Computed shape features for {n} cells. "
          f"Feature stats: mean≈{feats.mean(axis=0).round(2)} "
          f"std≈{feats.std(axis=0).round(2)}", flush=True)
    return lookup


def build_combined_feature_lookup(cbr_path: Path, k: int = 10, radius: float = 100.0):
    """Concatenate 5-dim neighbourhood and 7-dim morphology features.

    Returns: dict mapping cell_id → np.ndarray shape (12,). The first 5
    dimensions are exactly `build_spatial_feature_lookup`; the last 7 are
    exactly `build_shape_feature_lookup`. This ordering lets evaluation reuse
    the same lookup for mixed checkpoints, e.g. a new 12-dim L1 head with older
    5-dim L2 heads.
    """
    spatial = build_spatial_feature_lookup(cbr_path, k=k, radius=radius)
    shape = build_shape_feature_lookup(cbr_path)
    all_ids = sorted(set(spatial) | set(shape))
    zero_spatial = zero_features()
    zero_shape = zero_shape_features()
    lookup = {
        int(cid): np.concatenate([
            spatial.get(cid, zero_spatial),
            shape.get(cid, zero_shape),
        ]).astype(np.float32)
        for cid in all_ids
    }
    print(f"  Combined feature lookup ready: {len(lookup)} cells × "
          f"{COMBINED_FEATURE_DIM} features.", flush=True)
    return lookup
