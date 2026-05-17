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

    We look at the **per-cluster peak positions** rather than a single COM.
    Attention-rollout CAMs (Phikon, flat ViT) frequently produce two or
    more symmetric off-centre hotspots; their COM cancels back to the
    middle of the patch, so a COM-based check would silently miss them.
    Instead we collect every pixel ≥ 0.85 × peak (top-15 % of intensity)
    and ask: is **any** of those pixels more than `threshold` of the patch
    extent away from the centre? That triggers on single sharp peaks
    (GradCAM, virchow2 rollout) and on multi-peak symmetric rollouts
    (phikon, flat ViT) alike. 0.85 is high enough that diffuse background
    pixels don't qualify; lower cutoffs let in too much filler that drags
    the result back to centre.
    """
    if cam is None:
        return False
    arr = np.asarray(cam, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return False
    h, w = arr.shape
    peak = float(arr.max())
    floor = float(arr.min())
    # No contrast → not a real attention map; abstain.
    if peak - floor < 1e-3:
        return False
    cy_center = (h - 1) / 2.0
    cx_center = (w - 1) / 2.0
    cutoff = 0.85 * peak
    ys, xs = np.nonzero(arr >= cutoff)
    if ys.size == 0:
        return False
    # Reject the degenerate case where the cutoff catches >25 % of pixels
    # — that means there is no localised peak, just a broad bright field,
    # and "max distance from centre" would falsely fire on corner pixels.
    if ys.size > 0.25 * arr.size:
        return False
    # Per-hotspot offsets normalised by patch extent. max across hotspots so
    # one off-centre peak is enough to trigger, even when paired with a
    # symmetric partner near the opposite side.
    dy = np.abs(ys.astype(np.float32) - cy_center) / h
    dx = np.abs(xs.astype(np.float32) - cx_center) / w
    return float(np.max(np.maximum(dy, dx))) > threshold
