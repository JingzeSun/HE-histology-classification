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
