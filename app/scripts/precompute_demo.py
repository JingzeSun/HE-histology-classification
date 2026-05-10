"""Run the 3 deployment models on the chosen demo cell ONCE on the server,
and save their predictions + ScoreCAM heatmaps to disk.

The streamlit demo then loads these pickles instantly (mocking real-time
inference for a 30-second video).

Outputs (relative to project root):
    app/assets/demo/predictions/e2e_virchow2.pkl
    app/assets/demo/predictions/stagewise_resnet.pkl
    app/assets/demo/predictions/flat_vit.pkl

Each pickle is a `PredictionResult` (defined in app.core.types). The pickle
includes lineage probs, subtype probs, picked class, ScoreCAM heatmap,
and the `extras` dict (routing, spatial_used, etc).

Run on the SERVER (where Virchow2 / Phikon / spatial cbr.csv all exist):

    python -m app.scripts.precompute_demo

Optional: use --no-virchow2 / --no-stagewise / --no-flat to skip a model
(handy if one of them is broken or you just want to refresh one).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.inference import E2EPredictor, FlatPredictor, StagewisePredictor
from app.core.registry import get_entry


# ------------------------------------------------------------
# Output layout (mirror keys to ModelEntry's (pipeline, backbone))
# ------------------------------------------------------------

DEMO_DIR = PROJECT_ROOT / "app" / "assets" / "demo"
PRED_DIR = DEMO_DIR / "predictions"
META_PATH = DEMO_DIR / "demo_cell.json"

# (pipeline, backbone, output filename) for each model we want to precompute.
TARGETS = [
    ("e2e",       "virchow2", "e2e_virchow2.pkl",     E2EPredictor),
    ("stagewise", "resnet",   "stagewise_resnet.pkl", StagewisePredictor),
    ("flat",      "vit",      "flat_vit.pkl",         FlatPredictor),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--aux-fusion-threshold", type=float, default=0.0,
                   help="Imm-Str aux fusion threshold for E2E (0=disabled, "
                        "matching deployment-default).")
    p.add_argument("--no-virchow2",  action="store_true")
    p.add_argument("--no-stagewise", action="store_true")
    p.add_argument("--no-flat",      action="store_true")
    p.add_argument("--no-cam",       action="store_true",
                   help="Skip Score-CAM (faster, but the demo will only show "
                        "the input image without a heatmap overlay).")
    return p.parse_args()


def main():
    args = parse_args()

    if not META_PATH.exists():
        raise FileNotFoundError(
            f"{META_PATH} missing — run `python -m app.scripts.pick_demo_cell` first."
        )
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    cell_id = int(meta["cell_id"])
    spatial_vec = np.asarray(meta["spatial_vec"], dtype=np.float32)
    img_path = PROJECT_ROOT / meta["image_relpath"]
    if not img_path.exists():
        raise FileNotFoundError(f"Demo PNG missing: {img_path}")

    image = Image.open(img_path).convert("RGB")
    print(f"Demo cell: {cell_id}  ({meta['subtype_class']})", flush=True)
    print(f"  image  : {img_path}  size={image.size}", flush=True)
    print(f"  spatial: {[round(float(v), 3) for v in spatial_vec]}", flush=True)
    print()

    PRED_DIR.mkdir(parents=True, exist_ok=True)

    skip = {
        "virchow2": args.no_virchow2,
        "resnet":   args.no_stagewise,
        "vit":      args.no_flat,
    }

    for pipeline, backbone, fname, predictor_cls in TARGETS:
        if skip[backbone]:
            print(f"[skip] {pipeline} · {backbone}")
            continue
        try:
            entry = get_entry(pipeline, backbone)
        except KeyError as e:
            print(f"[FAIL] {pipeline} · {backbone}: {e}")
            continue
        if not entry.available:
            print(f"[FAIL] {pipeline} · {backbone}: checkpoint not available "
                  f"(local: {entry.ckpt_path}, hf: {entry.hf_repo})")
            continue

        print(f"=== {pipeline} · {backbone} → {fname} ===", flush=True)
        t0 = time.time()
        predictor = predictor_cls(entry, aux_fusion_threshold=args.aux_fusion_threshold)
        # Spatial pathway: pass the pre-computed vec directly so we don't depend
        # on the spatial lookup being warm.
        kwargs = {"with_cam": not args.no_cam}
        if pipeline in ("e2e", "stagewise"):
            kwargs["cell_id"] = cell_id
            kwargs["spatial_vec"] = spatial_vec
        result = predictor.predict(image, **kwargs)
        elapsed = time.time() - t0
        print(f"  predicted {result.subtype_pred} (lineage={result.lineage_pred}) "
              f"conf={result.confidence:.3f}  in {elapsed:.1f}s", flush=True)
        if isinstance(result.extras, dict):
            print(f"  extras   : {result.extras}", flush=True)

        out_path = PRED_DIR / fname
        with out_path.open("wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  saved    : {out_path}", flush=True)
        print()

    # Index file lists what's available so the demo loader doesn't have to glob.
    available = {
        backbone: fname
        for _, backbone, fname, _ in TARGETS
        if not skip[backbone] and (PRED_DIR / fname).exists()
    }
    (PRED_DIR / "index.json").write_text(
        json.dumps({
            "cell_id": cell_id,
            "image_relpath": meta["image_relpath"],
            "predictions": available,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Index → {PRED_DIR / 'index.json'}")
    print(f"Done. {len(available)} prediction(s) cached.")


if __name__ == "__main__":
    main()
