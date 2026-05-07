"""Predictor interface. UI only ever calls predict()."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from PIL import Image

from .registry import ModelEntry, get_entry
from .types import (
    BackboneKind,
    PipelineKind,
    PredictionResult,
    SUBTYPE_OFFSETS,
    lineage_of_subtype,
)


class Predictor(ABC):
    """One instance per (pipeline, backbone)."""

    def __init__(self, entry: ModelEntry):
        self.entry = entry

    @abstractmethod
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        ...


class MockPredictor(Predictor):
    """Fake but stable outputs. Same image -> same prediction.

    Lets us click through the UI before any real checkpoint exists.
    """

    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        rng = np.random.default_rng(seed=hash(image.tobytes()) % (2**32))

        lineage_logits = rng.normal(size=3)
        lineage_probs = _softmax(lineage_logits)

        subtype_logits = rng.normal(size=14)
        subtype_probs = _softmax(subtype_logits)

        subtype_pred = int(subtype_probs.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        cam = None
        if with_cam:
            h, w = 224, 224
            cam = rng.random(size=(h, w)).astype(np.float32)
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        result = PredictionResult(
            lineage_probs=lineage_probs,
            subtype_probs_global=subtype_probs,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(subtype_probs[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={"mock": True},
        )
        result.validate()
        return result


# ---- Real predictor stubs -------------------------------------------------
# Lazy imports inside methods so the app boots even if pipeline code is broken.


class E2EPredictor(Predictor):
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        # TODO: use pipeline.e2e + ScoreCAM.
        # 1. load model (cached) 2. preprocess to (1,3,224,224) 3. forward
        # 4. splice 3 subtype heads into one 14-dim vector 5. optional CAM
        raise NotImplementedError("E2EPredictor pending checkpoint + glue code")


class StagewisePredictor(Predictor):
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        # TODO: load L1 + 3 L2 models. Reuse the column re-map from
        # pipeline/stagewise/e2e_test.py (alphabetical -> LINEAGES order).
        raise NotImplementedError("StagewisePredictor pending checkpoint + glue code")


class FlatPredictor(Predictor):
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        # TODO: pick the source first (legacy flat/ vs new flat14 in stagewise).
        raise NotImplementedError("FlatPredictor pending source decision")


_PREDICTOR_CLASSES = {
    "e2e": E2EPredictor,
    "stagewise": StagewisePredictor,
    "flat": FlatPredictor,
}


def get_predictor(
    pipeline: PipelineKind,
    backbone: BackboneKind,
    *,
    use_mock: bool = False,
) -> Predictor:
    """Pick a predictor. Set use_mock=True to bypass real models."""
    entry = get_entry(pipeline, backbone)
    if use_mock:
        return MockPredictor(entry)
    cls = _PREDICTOR_CLASSES[pipeline]
    return cls(entry)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()
