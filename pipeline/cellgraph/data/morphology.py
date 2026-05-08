"""Per-cell morphology + stain features (16-d total).

Two groups:

POLYGON-only (11-d, can be precomputed once per cell from cbr.csv):
    [0]  log_area              : log(polygon area)         — size invariant under scale aug
    [1]  log_perimeter         : log(perimeter)
    [2]  circularity           : 4π·A / P²                 — 1.0 = circle, ↓ for elongated
    [3]  eccentricity          : √(1 - λ₂/λ₁)              — 0 = round, →1 = line
    [4]  log_major_axis        : log(2·√λ₁)
    [5]  log_aspect_ratio      : log(major/minor)
    [6]  solidity              : A / convex_hull_area       — 1.0 = convex; <<1 = concave
    [7]  extent                : A / bbox_area              — fill ratio of bounding box
    [8]  hu_moment_1           : log-magnitude Hu invariant — rotation/scale invariant
    [9]  hu_moment_2           : log-magnitude
    [10] hu_moment_3           : log-magnitude

STAIN (5-d, requires the RGB patch + mask, computed at sample time):
    [11] mean_h                : mean H&E hematoxylin density inside cell mask
    [12] mean_e                : mean eosin density
    [13] std_h                 : within-cell variance of hematoxylin
    [14] std_e                 : within-cell variance of eosin
    [15] hema_ratio            : H / (H + E)               — chromatin-rich vs cytoplasm-rich

Hematoxylin stains nuclei dark blue/purple; eosin stains cytoplasm pink. Their
ratio inside a cell discriminates lymphocytes (H-dominant, small) from
endothelial/stromal (E-dominant, elongated).

These features are deliberately scale/rotation-invariant where possible, so
they survive the train-time geometric augmentations (rot/flip/elastic).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

POLYGON_FEATURE_DIM = 11
STAIN_FEATURE_DIM = 5
TOTAL_MORPHOLOGY_DIM = POLYGON_FEATURE_DIM + STAIN_FEATURE_DIM  # 16


# ------------------------------------------------------------
# Polygon (11-d)
# ------------------------------------------------------------

def _shoelace_area(poly: np.ndarray) -> float:
    """Signed polygon area via shoelace formula (positive value returned)."""
    x = poly[:, 1]
    y = poly[:, 0]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _perimeter(poly: np.ndarray) -> float:
    diffs = np.roll(poly, -1, axis=0) - poly
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _convex_hull_area_perimeter(poly: np.ndarray):
    """Andrew's monotone chain for convex hull. Returns (area, perimeter)."""
    pts = poly[np.lexsort((poly[:, 0], poly[:, 1]))]  # sort by x then y
    if len(pts) < 3:
        return _shoelace_area(poly), _perimeter(poly)

    def cross(o, a, b):
        return (a[1] - o[1]) * (b[0] - o[0]) - (a[0] - o[0]) * (b[1] - o[1])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1])
    return _shoelace_area(hull), _perimeter(hull)


def _hu_moments(poly: np.ndarray) -> np.ndarray:
    """First three Hu invariant moments computed from polygon vertex point cloud
    (uniformly sampled approximation — sufficient as a feature, not an exact
    image moment). Returns log10(|Iᵢ|) clipped to [-12, 12] for numerical stability.
    """
    centered = poly - poly.mean(axis=0, keepdims=True)
    y, x = centered[:, 0], centered[:, 1]
    n = max(len(poly), 1)
    m20 = (x * x).sum() / n
    m02 = (y * y).sum() / n
    m11 = (x * y).sum() / n
    m30 = (x * x * x).sum() / n
    m12 = (x * y * y).sum() / n
    m21 = (x * x * y).sum() / n
    m03 = (y * y * y).sum() / n

    # Normalise (eta = mu_pq / mu_00^((p+q)/2 + 1))
    s = max(np.sqrt(m20 + m02), 1e-9)
    n20 = m20 / (s ** 2)
    n02 = m02 / (s ** 2)
    n11 = m11 / (s ** 2)
    n30 = m30 / (s ** 3)
    n12 = m12 / (s ** 3)
    n21 = m21 / (s ** 3)
    n03 = m03 / (s ** 3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4 * (n11 ** 2)
    h3 = (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2

    out = np.array([h1, h2, h3], dtype=np.float32)
    return np.clip(np.log10(np.abs(out) + 1e-12), -12.0, 12.0).astype(np.float32)


def polygon_features(poly_yx: np.ndarray) -> np.ndarray:
    """Compute 11-d geometric features from a (V, 2) polygon."""
    if poly_yx.ndim != 2 or poly_yx.shape[1] != 2 or len(poly_yx) < 3:
        return np.zeros(POLYGON_FEATURE_DIM, dtype=np.float32)

    area = _shoelace_area(poly_yx)
    perimeter = _perimeter(poly_yx)
    circularity = (4.0 * np.pi * area) / max(perimeter * perimeter, 1e-9)

    centered = poly_yx - poly_yx.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T) if len(centered) > 1 else np.eye(2)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 1e-9, None)
    lam_max, lam_min = float(eigvals[-1]), float(eigvals[0])
    eccentricity = float(np.sqrt(max(0.0, 1.0 - lam_min / lam_max)))
    major = 2.0 * float(np.sqrt(lam_max))
    minor = 2.0 * float(np.sqrt(lam_min))
    aspect = major / max(minor, 1e-9)

    hull_area, _hull_per = _convex_hull_area_perimeter(poly_yx)
    solidity = area / max(hull_area, 1e-9)

    y_min, y_max = float(poly_yx[:, 0].min()), float(poly_yx[:, 0].max())
    x_min, x_max = float(poly_yx[:, 1].min()), float(poly_yx[:, 1].max())
    bbox_area = max((y_max - y_min) * (x_max - x_min), 1e-9)
    extent = area / bbox_area

    hu = _hu_moments(poly_yx)

    return np.array(
        [
            np.log(max(area, 1e-9)),
            np.log(max(perimeter, 1e-9)),
            float(np.clip(circularity, 0.0, 1.5)),
            eccentricity,
            np.log(max(major, 1e-9)),
            np.log(max(aspect, 1e-9)),
            float(np.clip(solidity, 0.0, 1.5)),
            float(np.clip(extent, 0.0, 1.5)),
            float(hu[0]),
            float(hu[1]),
            float(hu[2]),
        ],
        dtype=np.float32,
    )


# ------------------------------------------------------------
# Stain (5-d)
# ------------------------------------------------------------

# H&E stain matrix from Macenko et al. — common reference.
# Rows = stains (H, E, residual). Each row = unit vector in OD space.
_HE_STAIN_MATRIX = np.array(
    [
        [0.5626, 0.7201, 0.4062],   # Hematoxylin
        [0.2159, 0.8012, 0.5581],   # Eosin
        [-0.5781, 0.0573, 0.8133],  # Residual (DAB-like, mostly noise on H&E)
    ],
    dtype=np.float32,
)


def _rgb_to_od(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert RGB (uint8, ...x3) to optical density (float32). Vectorised."""
    rgb_norm = rgb_uint8.astype(np.float32) / 255.0
    rgb_norm = np.clip(rgb_norm, 1e-3, 1.0)
    return -np.log(rgb_norm)  # OD = -log(I/I0) with I0=1


def stain_features(rgb_uint8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute 5-d stain stats inside the cell mask.

    Args:
        rgb_uint8: (H, W, 3) uint8 image patch.
        mask:      (H, W) bool/uint8 — non-zero = inside cell.

    Returns:
        (5,) float32 = [mean_H, mean_E, std_H, std_E, hema_ratio].
    """
    inside = mask > 0
    if inside.sum() < 4:
        return np.zeros(STAIN_FEATURE_DIM, dtype=np.float32)

    od = _rgb_to_od(rgb_uint8)             # (H, W, 3)
    pixels_od = od[inside]                  # (N, 3)
    # Decompose into H/E densities. Pseudo-inverse works directly (3x3 stain matrix).
    he = pixels_od @ np.linalg.pinv(_HE_STAIN_MATRIX).T  # (N, 3)
    he = np.clip(he, 0.0, None)
    h, e = he[:, 0], he[:, 1]
    mean_h = float(h.mean())
    mean_e = float(e.mean())
    std_h = float(h.std())
    std_e = float(e.std())
    hema_ratio = mean_h / max(mean_h + mean_e, 1e-6)

    return np.array([mean_h, mean_e, std_h, std_e, hema_ratio], dtype=np.float32)


# ------------------------------------------------------------
# Combined builder + cache loader
# ------------------------------------------------------------

def build_polygon_feature_lookup(polygons: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """Precompute polygon-only features for every cell. Stain features still
    need the image, so they are computed at sample time."""
    return {cid: polygon_features(poly) for cid, poly in polygons.items()}


def zero_morphology() -> np.ndarray:
    return np.zeros(TOTAL_MORPHOLOGY_DIM, dtype=np.float32)
