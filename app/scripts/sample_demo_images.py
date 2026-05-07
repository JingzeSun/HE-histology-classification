"""Copy 3 sample images per class into app/assets/demo_images/<class>/.

Run:
    python -m app.scripts.sample_demo_images
"""
from __future__ import annotations

import shutil
from pathlib import Path

from app.core.config import APP_ROOT, DATA_ROOT


SAMPLES_PER_CLASS = 3
SKIP_DIRS = {"metadata_code"}


def main() -> None:
    if not DATA_ROOT.exists():
        raise SystemExit(f"Data root not found: {DATA_ROOT}")

    out_root = APP_ROOT / "assets" / "demo_images"
    out_root.mkdir(parents=True, exist_ok=True)

    classes = sorted(p for p in DATA_ROOT.iterdir() if p.is_dir() and p.name not in SKIP_DIRS)
    total = 0
    for cls_dir in classes:
        out_dir = out_root / cls_dir.name
        out_dir.mkdir(exist_ok=True)
        for src in sorted(cls_dir.glob("*.png"))[:SAMPLES_PER_CLASS]:
            dst = out_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                total += 1

    print(f"copied {total} images")


if __name__ == "__main__":
    main()
