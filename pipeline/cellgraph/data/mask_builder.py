"""Build per-cell binary masks aligned to the variable-size PNG patches.

PNG export convention (see Data/metadata_code/register_and_export_images.R):

    For each cell with cbr.csv polygon vertices (axis-0=y, axis-1=x):
        y_min_R = floor(min(axis-0)) - ext
        y_max_R = ceil(max(axis-0))  + ext
        x_min_R = floor(min(axis-1)) - ext
        x_max_R = ceil(max(axis-1))  + ext
        # R clips to image bounds via pmax(_, 1) / pmin(_, dim).
        image_sub = image[y_min_R:y_max_R, x_min_R:x_max_R, :]   # R is 1-indexed

    PNG dimensions:  H = y_max_R - y_min_R + 1,  W = x_max_R - x_min_R + 1
    Loaded with PIL: numpy array shape is (H, W, 3).

For a polygon vertex at (axis-0=v_y, axis-1=v_x), its location in the
loaded numpy PNG is approximately:

    row    = v_y - (floor(v_y_min) - ext)
    col    = v_x - (floor(v_x_min) - ext)

(There is a sub-pixel R-1-indexing-vs-numpy-0-indexing offset of about
1px which is washed out at any reasonable downsample size; we ignore it.)

For cells near the H&E image boundary, R clips the crop, so the actual
PNG H/W will be smaller than the unclipped expected size. We detect this
and rasterize the polygon at its (possibly out-of-bounds) computed
coordinates — cv2.fillPoly handles clipping automatically.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

DEFAULT_EXT = 100  # the project always exports with ext=100 (cell_<id>_100.png)


# ------------------------------------------------------------
# cbr.csv loading
# ------------------------------------------------------------

def load_cell_polygons(cbr_path: Path) -> Dict[int, np.ndarray]:
    """Load cbr.csv into {cell_id: (V, 2) array of [axis-0, axis-1] = [y, x]}.

    Each cell typically has V=13 boundary vertices, but a few have
    different counts (R export does not enforce a fixed vertex count).
    """
    accum: Dict[int, list] = defaultdict(list)
    with cbr_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                cid = int(float(row["index"]))
                y = float(row["axis-0"])
                x = float(row["axis-1"])
            except (KeyError, ValueError, TypeError):
                continue
            accum[cid].append((y, x))
    return {cid: np.asarray(verts, dtype=np.float32) for cid, verts in accum.items()}


# ------------------------------------------------------------
# Per-cell mask construction
# ------------------------------------------------------------

def _png_origin(poly_yx: np.ndarray, ext: int) -> Tuple[int, int]:
    """Compute the (y0, x0) origin in registered H&E pixel coords that
    corresponds to PNG numpy row 0, col 0.

    Returns the *unclipped* origin. For cells at image boundary this may
    be negative; the rasterizer handles negative offsets correctly.
    """
    y0 = int(np.floor(poly_yx[:, 0].min())) - ext
    x0 = int(np.floor(poly_yx[:, 1].min())) - ext
    return y0, x0


def build_cell_mask(
    poly_yx: np.ndarray,
    png_hw: Tuple[int, int],
    ext: int = DEFAULT_EXT,
) -> np.ndarray:
    """Rasterize the polygon for ONE cell into a mask matching its PNG dims.

    Args:
        poly_yx:  (V, 2) [axis-0, axis-1] vertices in registered H&E coords.
        png_hw:   (H, W) of the loaded PNG (numpy convention).
        ext:      margin used during R export (default 100).

    Returns:
        mask: (H, W) uint8 array, 1 inside polygon, 0 outside.
    """
    H, W = png_hw
    y0, x0 = _png_origin(poly_yx, ext)
    # Local polygon in PNG coordinates: row = y - y0, col = x - x0.
    pts_local = np.stack(
        [
            poly_yx[:, 1] - x0,  # cv2 wants (col, row) = (x, y) per point
            poly_yx[:, 0] - y0,
        ],
        axis=1,
    ).round().astype(np.int32)

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_local], color=1)
    return mask


# ------------------------------------------------------------
# Neighbor mask (other cells inside the same patch)
# ------------------------------------------------------------

def build_cell_and_neighbor_masks(
    target_poly: np.ndarray,
    target_png_hw: Tuple[int, int],
    neighbor_polys: list,
    ext: int = DEFAULT_EXT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (target_mask, neighbor_mask) both in PNG-local coords.

    The target's PNG origin defines the coordinate frame; any neighbor
    cell whose polygon overlaps the PNG window is rasterized into
    `neighbor_mask`. Out-of-bounds vertices are clipped by cv2.

    Args:
        target_poly:    (V, 2) vertices of the target cell.
        target_png_hw:  (H, W) of the target's PNG.
        neighbor_polys: list of (V_i, 2) polygons for OTHER cells nearby.
                        Caller is responsible for prefiltering by centroid
                        distance; this function rasterizes them all.

    Returns:
        target_mask:    (H, W) uint8 — the target cell only.
        neighbor_mask:  (H, W) uint8 — union of all neighbor cells (target excluded).
    """
    H, W = target_png_hw
    y0, x0 = _png_origin(target_poly, ext)

    target_mask = build_cell_mask(target_poly, target_png_hw, ext=ext)

    neighbor_mask = np.zeros((H, W), dtype=np.uint8)
    for poly in neighbor_polys:
        pts_local = np.stack(
            [poly[:, 1] - x0, poly[:, 0] - y0],
            axis=1,
        ).round().astype(np.int32)
        cv2.fillPoly(neighbor_mask, [pts_local], color=1)

    # Make sure the target is not double-counted in neighbors.
    neighbor_mask = np.where(target_mask > 0, 0, neighbor_mask).astype(np.uint8)
    return target_mask, neighbor_mask
