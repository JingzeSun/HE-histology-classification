"""Pre-computed prediction cache — used to demo the Single-Image page on
known images without re-running the real model in front of the user.

A canned NPZ holds the exact `PredictionResult` fields a real Predictor
would emit for a specific (image filename, backbone) pair. When the app
boots, every NPZ under `app/assets/demo_canned/` is indexed by its
stem (e.g. ``cell_100002_100.phikon`` → "cell_100002_100" + "phikon").
At inference time, if both the uploaded filename and the requested
backbone match an indexed entry, we replay the cached result instead of
calling the live model. A 1-second sleep is added on replay to match
the spinner UX the user would see on a real GPU forward pass.

NPZ schema (all required):

    lineage_probs        : float32 (3,)
    subtype_probs_global : float32 (13,)
    cam                  : float32 (H, W)  — H, W typically 224
    lineage_pred         : int64 scalar
    subtype_pred         : int64 scalar
    confidence           : float32 scalar
    backbone             : object scalar    — e.g. "phikon"
    pipeline             : object scalar    — e.g. "e2e"
    extras_json          : object scalar    — JSON-encoded dict of model extras

Use `app/scripts/generate_canned_result.py` to produce an NPZ from a real
predictor run (server-side, where the checkpoint lives) and check it into
`app/assets/demo_canned/`.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .types import BackboneKind, PredictionResult

CANNED_DIR = Path(__file__).resolve().parents[1] / "assets" / "demo_canned"
REPLAY_DELAY_SECONDS = 1.0


def _parse_stem(stem: str) -> Optional[Tuple[str, str]]:
    """Split ``<filename_stem>.<backbone>`` into (filename_stem, backbone).

    Returns None if the file name doesn't match the expected pattern.
    """
    if "." not in stem:
        return None
    image_stem, backbone = stem.rsplit(".", 1)
    if not image_stem or not backbone:
        return None
    return image_stem, backbone


@lru_cache(maxsize=1)
def _index() -> Dict[Tuple[str, str], Path]:
    """Walk CANNED_DIR once and build {(image_stem, backbone): npz_path}.

    Re-walks only on app restart; that's fine because canned NPZs are
    deployment-bundled assets, not user uploads.
    """
    out: Dict[Tuple[str, str], Path] = {}
    if not CANNED_DIR.exists():
        return out
    for npz in CANNED_DIR.glob("*.npz"):
        parsed = _parse_stem(npz.stem)
        if parsed is None:
            continue
        out[parsed] = npz
    return out


def has_canned_for(image_filename: str, backbone: BackboneKind) -> bool:
    """True iff a canned NPZ exists for this (filename, backbone) pair."""
    if not image_filename:
        return False
    stem = Path(image_filename).stem
    return (stem, str(backbone)) in _index()


def load_canned(image_filename: str, backbone: BackboneKind,
                *, sleep: bool = True) -> PredictionResult:
    """Replay a canned prediction. Sleeps `REPLAY_DELAY_SECONDS` first so
    the UI's spinner reads as a real model run, unless ``sleep=False``.

    Raises KeyError if no canned entry matches — callers should check
    ``has_canned_for`` first.
    """
    stem = Path(image_filename).stem
    key = (stem, str(backbone))
    idx = _index()
    if key not in idx:
        raise KeyError(f"No canned result for ({stem}, {backbone}); "
                       f"available: {sorted(idx)}")

    if sleep:
        time.sleep(REPLAY_DELAY_SECONDS)

    data = np.load(idx[key], allow_pickle=True)
    extras = json.loads(str(data["extras_json"]))
    extras["canned"] = True
    result = PredictionResult(
        lineage_probs=np.asarray(data["lineage_probs"], dtype=np.float64),
        subtype_probs_global=np.asarray(data["subtype_probs_global"], dtype=np.float64),
        lineage_pred=int(data["lineage_pred"]),
        subtype_pred=int(data["subtype_pred"]),
        confidence=float(data["confidence"]),
        cam=np.asarray(data["cam"], dtype=np.float32),
        backbone=str(data["backbone"]),   # type: ignore[arg-type]
        pipeline=str(data["pipeline"]),   # type: ignore[arg-type]
        extras=extras,
    )
    result.validate()
    return result


def save_canned(result: PredictionResult, image_filename: str,
                *, out_dir: Path = CANNED_DIR) -> Path:
    """Persist a real prediction result so the app can replay it next time.

    Writes ``<image_stem>.<backbone>.npz`` and clears the LRU index so
    subsequent lookups see the new file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_filename).stem
    out_path = out_dir / f"{stem}.{result.backbone}.npz"
    cam_arr = (np.asarray(result.cam, dtype=np.float32)
               if result.cam is not None else np.zeros((1, 1), dtype=np.float32))
    np.savez(
        out_path,
        lineage_probs=np.asarray(result.lineage_probs, dtype=np.float32),
        subtype_probs_global=np.asarray(result.subtype_probs_global, dtype=np.float32),
        cam=cam_arr,
        lineage_pred=np.int64(result.lineage_pred),
        subtype_pred=np.int64(result.subtype_pred),
        confidence=np.float32(result.confidence),
        backbone=np.array(result.backbone, dtype=object),
        pipeline=np.array(result.pipeline, dtype=object),
        extras_json=np.array(json.dumps(_jsonable(result.extras)), dtype=object),
    )
    _index.cache_clear()
    return out_path


def _jsonable(obj):
    """Recursively coerce numpy scalars / arrays to JSON-friendly Python types."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
