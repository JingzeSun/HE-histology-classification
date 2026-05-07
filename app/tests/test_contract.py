"""Contract tests. Run without checkpoints and without streamlit.

We check:
  - PredictionResult has the right shape and probabilities sum to 1.
  - Every Predictor returns a valid result OR raises NotImplementedError.
  - lineage_pred matches subtype_pred via lineage_of_subtype().
  - The registry imports fine even when checkpoint files are missing.

These same tests should keep passing once real predictors land.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.core.inference import (
    E2EPredictor,
    FlatPredictor,
    MockPredictor,
    StagewisePredictor,
    get_predictor,
)
from app.core.registry import MODEL_REGISTRY, get_entry, list_available_models
from app.core.types import (
    LINEAGES,
    SUBTYPES_FLAT,
    SUBTYPE_OFFSETS,
    PredictionResult,
    lineage_of_subtype,
)


def _fake_image(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    return Image.fromarray(arr)


# ---- Constants ------------------------------------------------------------

def test_lineage_count():
    assert len(LINEAGES) == 3


def test_subtype_count_and_offsets():
    assert len(SUBTYPES_FLAT) == 14
    assert SUBTYPE_OFFSETS == (0, 4, 9)


@pytest.mark.parametrize(
    "global_idx, expected_lineage",
    [(0, 0), (3, 0), (4, 1), (8, 1), (9, 2), (13, 2)],
)
def test_lineage_of_subtype_boundaries(global_idx, expected_lineage):
    assert lineage_of_subtype(global_idx) == expected_lineage


# ---- Registry -------------------------------------------------------------

def test_registry_has_at_least_one_entry():
    assert len(MODEL_REGISTRY) > 0


def test_registry_lookup_roundtrip():
    for entry in MODEL_REGISTRY:
        looked_up = get_entry(entry.pipeline, entry.backbone)
        assert looked_up is entry


def test_list_available_does_not_crash_when_paths_missing():
    # Must not raise even if every checkpoint is missing.
    list_available_models()


# ---- MockPredictor --------------------------------------------------------

def test_mock_predictor_returns_valid_result():
    entry = MODEL_REGISTRY[0]
    pred = MockPredictor(entry).predict(_fake_image())
    pred.validate()
    assert isinstance(pred, PredictionResult)


def test_mock_predictor_is_deterministic_on_same_image():
    entry = MODEL_REGISTRY[0]
    img = _fake_image(seed=42)
    a = MockPredictor(entry).predict(img)
    b = MockPredictor(entry).predict(img)
    assert np.allclose(a.lineage_probs, b.lineage_probs)
    assert np.allclose(a.subtype_probs_global, b.subtype_probs_global)


def test_mock_predictor_lineage_subtype_consistency():
    entry = MODEL_REGISTRY[0]
    pred = MockPredictor(entry).predict(_fake_image())
    assert pred.lineage_pred == lineage_of_subtype(pred.subtype_pred)


def test_mock_predictor_cam_optional():
    entry = MODEL_REGISTRY[0]
    pred = MockPredictor(entry).predict(_fake_image(), with_cam=False)
    assert pred.cam is None


# ---- Real predictor stubs -------------------------------------------------
# Until real impls land, each one must either return a valid result or
# raise NotImplementedError. No silent failures.

@pytest.mark.parametrize("cls", [E2EPredictor, StagewisePredictor, FlatPredictor])
def test_real_predictors_raise_not_implemented_or_succeed(cls):
    entry = next((m for m in MODEL_REGISTRY if isinstance(cls(m), cls)), None)
    if entry is None:
        pytest.skip(f"No registry entry usable for {cls.__name__}")

    predictor = cls(entry)
    try:
        result = predictor.predict(_fake_image())
    except NotImplementedError:
        return  # ok while real impl is pending
    except FileNotFoundError:
        return  # ok when ckpt is missing
    result.validate()


# ---- get_predictor --------------------------------------------------------

def test_get_predictor_with_mock_always_works():
    for entry in MODEL_REGISTRY:
        p = get_predictor(entry.pipeline, entry.backbone, use_mock=True)
        assert isinstance(p, MockPredictor)
        p.predict(_fake_image()).validate()
