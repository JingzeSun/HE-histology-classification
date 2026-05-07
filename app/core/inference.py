"""Predictor interface. UI only ever calls predict()."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .config import DEVICE, IMAGE_SIZE
from .registry import ModelEntry, get_entry
from .types import (
    BackboneKind,
    NUM_SUBTYPES,
    PipelineKind,
    PredictionResult,
    SUBTYPE_OFFSETS,
    lineage_of_subtype,
)


# Standard ImageNet normalisation; Phikon was trained with this and the
# foundation_loader does not bundle a custom processor.
_PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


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

        subtype_logits = rng.normal(size=NUM_SUBTYPES)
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


# ---- Real predictors ------------------------------------------------------


class E2EPredictor(Predictor):
    """End-to-end hierarchical model (lineage head + 3 subtype heads + flat aux).

    Image-only mode: spatial features are zeroed if the model has a spatial
    encoder. For the phikon EMA checkpoint this matches the 0.5878-acc
    "image-only" eval row in MODEL_DEPLOYMENT.md.
    """

    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        from .model_loader import load_for_entry

        model = load_for_entry(self.entry)

        x = _PREPROCESS(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(x)   # spatial=None → handled inside the model

        lineage_logits = out["lineage"][0].cpu().numpy()       # (3,)
        flat_logits = out["flat_logits"][0].cpu().numpy()      # (13,)
        # subtype_logits is a dict of {"lineage_0": (1,4), "lineage_1": (1,4), "lineage_2": (1,5)}
        subtype_logits = {k: v[0].cpu().numpy() for k, v in out["subtype_logits"].items()}

        lineage_probs, subtype_probs_global = _hierarchical_probs(
            lineage_logits=lineage_logits,
            subtype_logits=subtype_logits,
            flat_logits=flat_logits if self.entry.flat_blend_weight > 0 else None,
            routing=self.entry.routing,
            flat_blend_weight=self.entry.flat_blend_weight,
        )

        subtype_pred = int(subtype_probs_global.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        cam = _phikon_score_cam(model, x, target_lineage=lineage_pred) if with_cam else None

        result = PredictionResult(
            lineage_probs=lineage_probs,
            subtype_probs_global=subtype_probs_global,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(subtype_probs_global[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={"routing": self.entry.routing, "flat_blend": self.entry.flat_blend_weight},
        )
        result.validate()
        return result


class StagewisePredictor(Predictor):
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        raise NotImplementedError("StagewisePredictor pending checkpoint + glue code")


class FlatPredictor(Predictor):
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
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


# ---- Internals ------------------------------------------------------------


def _phikon_score_cam(model, x: torch.Tensor, target_lineage: int) -> np.ndarray:
    """Score-CAM heatmap for the predicted lineage class.

    Targets the patch-embedding conv inside the Phikon backbone, which yields
    a (768, 14, 14) feature map. ScoreCAM picks top-64 channels and does ~4
    batched forwards. On CPU this is the slow part of a single prediction.

    Returns a (224, 224) float32 array in [0, 1].
    """
    from pipeline.lib.evaluation.gradcam import ScoreCAM, select_target_layer

    target_layer = select_target_layer(model, "foundation")
    cam_fn = ScoreCAM(model, target_layer, batch_size=16, top_k=64)
    cam, _ = cam_fn(x, target_index=target_lineage)
    return cam.astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _hierarchical_probs(
    *,
    lineage_logits: np.ndarray,
    subtype_logits: dict,
    flat_logits: np.ndarray | None,
    routing: str,
    flat_blend_weight: float,
):
    """Mirrors the soft-routing + flat-blend math in pipeline.lib.evaluation.metrics
    but operates on a single sample rather than a batch.

    Returns (lineage_probs (3,), subtype_probs_global (14,)).
    """
    lineage_probs = _softmax(lineage_logits)

    if routing == "soft":
        # P(global subtype j) = P(lineage k) * P(subtype j | lineage k)
        global_probs = np.zeros(NUM_SUBTYPES, dtype=np.float64)
        for lin_idx, start in enumerate(SUBTYPE_OFFSETS):
            head = subtype_logits[f"lineage_{lin_idx}"]
            head_probs = _softmax(head)
            k = head_probs.shape[0]
            global_probs[start:start + k] = lineage_probs[lin_idx] * head_probs
        if flat_logits is not None and flat_blend_weight > 0:
            blend = float(np.clip(flat_blend_weight, 0.0, 1.0))
            global_probs = (1 - blend) * global_probs + blend * _softmax(flat_logits)
    else:  # hard routing — pick the argmax lineage's subtype head
        lineage_pred = int(lineage_probs.argmax())
        head_probs = _softmax(subtype_logits[f"lineage_{lineage_pred}"])
        global_probs = np.zeros(NUM_SUBTYPES, dtype=np.float64)
        start = SUBTYPE_OFFSETS[lineage_pred]
        global_probs[start:start + head_probs.shape[0]] = head_probs

    # Numerical safety
    s = global_probs.sum()
    if s > 0:
        global_probs = global_probs / s
    return lineage_probs.astype(np.float64), global_probs
