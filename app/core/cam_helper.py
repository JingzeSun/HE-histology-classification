"""CAM helpers. Real ScoreCAM lives in pipeline.lib.evaluation.gradcam."""
from __future__ import annotations

import numpy as np
from PIL import Image


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Paint a heatmap (values in [0, 1]) on top of an image."""
    import matplotlib.cm as cm

    base = image.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    base_arr = np.asarray(base, dtype=np.float32) / 255.0

    heat = cm.jet(cam)[..., :3].astype(np.float32)   # drop alpha
    blended = (1 - alpha) * base_arr + alpha * heat
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def cam_peak_offcenter(cam: np.ndarray, threshold: float = 0.15) -> bool:
    """True when the CAM's hot region sits far from the patch centre.

    A target cell is roughly centred in its 100×100 patch, so when the
    model's attention sits elsewhere, the prediction is being driven by
    surrounding tissue rather than the target cell itself.

    The centre-of-mass is computed only over pixels with activation
    ≥ 0.5 × peak — fixed quantile cutoffs (e.g. 90th percentile) leak
    diffuse low-attention background into the average and drag the COM
    back toward the image centre even when the true peak is at the edge.
    `threshold` is the fraction of image extent (0.15 ≈ 15 %).
    """
    if cam is None:
        return False
    arr = np.asarray(cam, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return False
    h, w = arr.shape
    peak = float(arr.max())
    if peak < 1e-8:
        return False
    cutoff = 0.5 * peak
    weights = np.where(arr >= cutoff, arr, 0.0)
    s = float(weights.sum())
    if s < 1e-8:
        return False
    ys, xs = np.indices(arr.shape)
    cy = float((ys * weights).sum() / s)
    cx = float((xs * weights).sum() / s)
    dy = abs(cy - (h - 1) / 2.0) / h
    dx = abs(cx - (w - 1) / 2.0) / w
    return max(dy, dx) > threshold
