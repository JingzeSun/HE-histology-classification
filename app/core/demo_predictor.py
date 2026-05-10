"""DemoPredictor: returns pre-computed PredictionResult from disk.

For 30-second video demos. The real models (especially Virchow2) take 5-10
seconds for ScoreCAM, which is too slow for a snappy demo. This predictor:

    1. Verifies the demo cell asset exists.
    2. Sleeps a configurable "fake compute time" (default 1.0s) so the UI
       still feels like inference is happening.
    3. Loads `app/assets/demo/predictions/<model>.pkl` and returns it.

If the cached file is missing it raises a clean error, so the operator
notices BEFORE going on stage that they forgot to run the server-side
precompute step.

Usage in a Streamlit page:

    from app.core.demo_predictor import DemoPredictor
    predictor = DemoPredictor(entry, fake_latency_s=1.0)
    result = predictor.predict(image, cell_id=demo_cell_id)
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .config import PROJECT_ROOT
from .inference import Predictor
from .registry import ModelEntry
from .types import PredictionResult


_DEMO_DIR = PROJECT_ROOT / "app" / "assets" / "demo"
_PRED_DIR = _DEMO_DIR / "predictions"
_INDEX_PATH = _PRED_DIR / "index.json"

# Map (pipeline, backbone) → cache filename (must match TARGETS in
# app/scripts/precompute_demo.py).
_CACHE_FILES = {
    ("e2e", "virchow2"):       "e2e_virchow2.pkl",
    ("stagewise", "resnet"):   "stagewise_resnet.pkl",
    ("flat", "vit"):           "flat_vit.pkl",
}


def demo_supports(entry: ModelEntry) -> bool:
    """True if there's a precomputed prediction for this entry's (pipeline, backbone)."""
    fname = _CACHE_FILES.get((entry.pipeline, entry.backbone))
    if fname is None:
        return False
    return (_PRED_DIR / fname).exists()


def load_demo_meta() -> Optional[dict]:
    """Return demo_cell.json contents (or None if it doesn't exist)."""
    meta_path = _DEMO_DIR / "demo_cell.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_demo_image() -> Optional[Image.Image]:
    """Return the demo PNG as a PIL.Image (or None)."""
    meta = load_demo_meta()
    if meta is None:
        return None
    img_path = PROJECT_ROOT / meta["image_relpath"]
    if not img_path.exists():
        return None
    return Image.open(img_path).convert("RGB")


def load_demo_index() -> dict:
    """Return the precomputed-prediction index, or {} if missing."""
    if not _INDEX_PATH.exists():
        return {}
    return json.loads(_INDEX_PATH.read_text(encoding="utf-8"))


class DemoPredictor(Predictor):
    """Pretends to predict by loading a precomputed PredictionResult."""

    def __init__(self, entry: ModelEntry, *, aux_fusion_threshold: float = 0.0,
                 fake_latency_s: float = 1.0):
        super().__init__(entry, aux_fusion_threshold=aux_fusion_threshold)
        self.fake_latency_s = float(fake_latency_s)

    def _cache_path(self) -> Path:
        fname = _CACHE_FILES.get((self.entry.pipeline, self.entry.backbone))
        if fname is None:
            raise FileNotFoundError(
                f"DemoPredictor: no precomputed cache mapped for "
                f"({self.entry.pipeline}, {self.entry.backbone}). "
                f"Add it to _CACHE_FILES."
            )
        path = _PRED_DIR / fname
        if not path.exists():
            raise FileNotFoundError(
                f"DemoPredictor: missing {path}. "
                f"Run `python -m app.scripts.precompute_demo` on the server "
                f"to regenerate."
            )
        return path

    def predict(self, image: Image.Image, with_cam: bool = True,
                cell_id: Optional[int] = None,
                spatial_vec: Optional[np.ndarray] = None,
                **_unused) -> PredictionResult:
        # Honour the fake latency BEFORE loading so the UI shows a spinner
        # for the configured duration, regardless of disk speed.
        if self.fake_latency_s > 0.0:
            time.sleep(self.fake_latency_s)

        with self._cache_path().open("rb") as f:
            result: PredictionResult = pickle.load(f)

        # If with_cam=False is explicitly requested, drop the cached CAM so
        # the UI doesn't render it. Otherwise keep whatever was precomputed.
        if not with_cam and result.cam is not None:
            result = PredictionResult(
                lineage_probs=result.lineage_probs,
                subtype_probs_global=result.subtype_probs_global,
                lineage_pred=result.lineage_pred,
                subtype_pred=result.subtype_pred,
                confidence=result.confidence,
                cam=None,
                backbone=result.backbone,
                pipeline=result.pipeline,
                extras={**result.extras, "demo": True, "cam_dropped": True},
            )
        else:
            # Tag the result so debug overlays can show "this came from cache".
            result.extras = {**result.extras, "demo": True}

        result.validate()
        return result
