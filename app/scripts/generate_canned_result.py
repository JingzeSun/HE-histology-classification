"""Generate a canned PredictionResult for the demo flow.

Runs the real predictor on a specified image (with spatial features on,
matching the demo UI defaults) and persists the output as a small NPZ
under ``app/assets/demo_canned/``. The Single-Image page picks it up
automatically the next time the user uploads the same filename with the
same backbone — see ``app/core/canned_results.py``.

Usage (run on a machine where the requested checkpoint is available):

    python -m app.scripts.generate_canned_result \\
        --pipeline e2e --backbone phikon \\
        --image Data/Invasive_Tumor/cell_100002_100.png

Add ``--no-spatial`` to capture an image-only run; default is spatial on.
Add ``--out path/to/file.npz`` to override the destination.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from app.core.canned_results import save_canned
from app.core.inference import get_predictor
from app.core.types import BackboneKind, PipelineKind


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache a real prediction as a "
                                            "canned NPZ for the demo flow.")
    p.add_argument("--pipeline", required=True,
                   choices=("e2e", "stagewise", "flat"))
    p.add_argument("--backbone", required=True,
                   choices=("resnet", "vit", "mobilenet",
                            "phikon", "uni", "virchow2"))
    p.add_argument("--image", required=True, type=Path,
                   help="Path to the input PNG (filename is used as the "
                        "canned key, so it must match what end-users upload).")
    p.add_argument("--no-spatial", action="store_true",
                   help="Run image-only (no cell_id lookup). Default: spatial on.")
    p.add_argument("--aux-threshold", type=float, default=0.0,
                   help="Hard Imm-Str aux fusion threshold (matches the "
                        "sidebar default of 0).")
    p.add_argument("--out", type=Path, default=None,
                   help="Override output path. Default: "
                        "app/assets/demo_canned/<image_stem>.<backbone>.npz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")

    image = Image.open(args.image).convert("RGB")

    predict_kwargs = {"with_cam": True}
    if not args.no_spatial:
        from pipeline.lib.data_utils import extract_cell_id
        cell_id = extract_cell_id(args.image)
        if cell_id is None:
            raise SystemExit(
                f"Cannot extract cell_id from {args.image.name} — filenames "
                "must look like cell_<id>_<size>.png. Pass --no-spatial to "
                "skip spatial features."
            )
        predict_kwargs["cell_id"] = cell_id

    predictor = get_predictor(
        args.pipeline, args.backbone,
        use_mock=False, aux_fusion_threshold=args.aux_threshold,
    )
    result = predictor.predict(image, **predict_kwargs)
    result.validate()

    out_dir = args.out.parent if args.out else None
    if args.out is not None:
        out_path = args.out
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        # save_canned uses the image filename, so move the result if --out
        # was overridden.
        stem_target = out_path.stem
        produced = save_canned(result, args.image.name, out_dir=out_dir)
        if produced.stem != stem_target:
            produced.rename(out_path)
            produced = out_path
    else:
        produced = save_canned(result, args.image.name)

    print(f"Saved canned result → {produced}")
    print(f"  pipeline={result.pipeline} backbone={result.backbone}")
    print(f"  subtype={result.subtype_pred}  lineage={result.lineage_pred}  "
          f"confidence={result.confidence:.4f}")
    print(f"  cam shape={None if result.cam is None else result.cam.shape}")


if __name__ == "__main__":
    main()
