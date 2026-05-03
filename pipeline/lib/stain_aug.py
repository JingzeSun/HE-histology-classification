"""HED stain augmentation for H&E pathology images.

Self-contained implementation (no skimage dependency). Uses the standard
Ruifrok-Johnston (2001) color deconvolution matrix.

Workflow:
    RGB → optical density (OD = -log((I+1)/256)) → HED concentrations →
    perturb H and E channels with small random multiplicative + additive jitter →
    HED → OD → RGB

The H (hematoxylin) channel captures nuclear staining.
The E (eosin) channel captures cytoplasm and extracellular matrix.
The third channel (DAB, residual) is not perturbed.

This is much cheaper than full Macenko normalization (no SVD per image),
and addresses the dominant source of variability in H&E imaging:
inter-batch / inter-scanner stain intensity differences.
"""
import numpy as np
from PIL import Image

# Standard H&E deconvolution matrix (Ruifrok & Johnston 2001)
# Rows are stain vectors in OD space.
_HED_FROM_RGB = np.linalg.inv(
    np.array([
        [0.65, 0.70, 0.29],   # H
        [0.07, 0.99, 0.11],   # E
        [0.27, 0.57, 0.78],   # DAB (residual)
    ], dtype=np.float64)
)
_RGB_FROM_HED = np.linalg.inv(_HED_FROM_RGB)


def _rgb_to_hed(arr: np.ndarray) -> np.ndarray:
    """arr: HxWx3 uint8 → HxWx3 float64 (HED concentrations)."""
    arr = arr.astype(np.float64) + 1.0  # avoid log(0)
    od = -np.log(arr / 256.0)
    return od.reshape(-1, 3) @ _HED_FROM_RGB


def _hed_to_rgb(hed_flat: np.ndarray, shape) -> np.ndarray:
    """hed_flat: (H*W)x3 → HxWx3 uint8."""
    od = hed_flat @ _RGB_FROM_HED
    rgb = np.exp(-od) * 256.0 - 1.0
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb.reshape(shape)


class HEDStainAugment:
    """Per-image HED stain jitter (multiplicative ± additive on H and E channels).

    Apply BEFORE ToTensor, on a PIL Image.

    Args:
        alpha: max multiplicative perturbation ratio (e.g. 0.05 → ×0.95 to ×1.05)
        beta:  max additive perturbation in OD-concentration units (e.g. 0.005)
        p:     probability of applying the augmentation
    """
    def __init__(self, alpha: float = 0.05, beta: float = 0.005, p: float = 0.8):
        self.alpha = alpha
        self.beta = beta
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.random() > self.p:
            return img
        arr = np.asarray(img.convert("RGB"))
        h, w = arr.shape[:2]
        hed = _rgb_to_hed(arr)

        # Independent perturbation per stain channel (H, E only; DAB untouched)
        for ch in (0, 1):
            mult = 1.0 + np.random.uniform(-self.alpha, self.alpha)
            add = np.random.uniform(-self.beta, self.beta)
            hed[:, ch] = hed[:, ch] * mult + add

        rgb = _hed_to_rgb(hed, (h, w, 3))
        return Image.fromarray(rgb)
