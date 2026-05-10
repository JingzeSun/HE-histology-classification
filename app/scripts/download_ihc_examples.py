"""Download example IHC stain images for the Single-Image page.

The Single-Image IHC card shows a small thumbnail next to each suggested
marker. This script populates `app/assets/ihc_examples/<marker>.jpg` from
open-licensed sources (Wikimedia Commons, the Human Protein Atlas web
viewer, NIH NCI image archives).

URLs are hand-picked, BUT the licensing of biomedical micrographs is a
moving target — verify each source's license note before redistributing
them. The defaults below are CC-BY or public-domain at time of writing
(2026-01). If a URL becomes 404 / re-licensed, replace it.

Run from project root:
    python -m app.scripts.download_ihc_examples

After running, restart streamlit so the IHC card picks up the new
thumbnails. (If a marker's file is missing, the page falls back to a
text-only card.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.ihc_assets import IHC_ASSETS_DIR, _safe_filename


# Hand-picked open-license example images. Replace freely with better
# matches; key is marker name (must match `app.core.ihc_assets._MARKER_META`).
# Caveat: image quality / staining intensity varies — these are illustrative,
# not "gold-standard" reference images. The demo only needs them to be
# visually recognisable as IHC.
_DEFAULT_URLS = {
    # Wikimedia Commons (CC-BY / CC-BY-SA / public-domain). These are
    # placeholders — please verify license on the upstream commons page.
    "CD68":   "https://upload.wikimedia.org/wikipedia/commons/9/9c/Histiocytic_sarcoma_-_2_-_very_high_mag.jpg",
    "CD163":  "https://upload.wikimedia.org/wikipedia/commons/b/b3/Histiocytic_sarcoma_-_5_-_very_high_mag.jpg",
    "CD20":   "https://upload.wikimedia.org/wikipedia/commons/a/a6/Mantle_cell_lymphoma_-_high_mag.jpg",
    "CD3":    "https://upload.wikimedia.org/wikipedia/commons/2/27/Lymph_node_with_T_cell_lymphoma_-_5_-_very_high_mag.jpg",
    "CD31":   "https://upload.wikimedia.org/wikipedia/commons/6/64/Hepatic_haemangioma_-_3_-_high_mag.jpg",
    "CD34":   "https://upload.wikimedia.org/wikipedia/commons/3/3e/Pleomorphic_dermal_sarcoma_2_-_high_mag.jpg",
    "ER":     "https://upload.wikimedia.org/wikipedia/commons/7/7c/Breast_carcinoma_-_oestrogen_receptor.jpg",
    "Ki67":   "https://upload.wikimedia.org/wikipedia/commons/9/9d/Ki67_high_HE_breast.jpg",
    "SMA":    "https://upload.wikimedia.org/wikipedia/commons/a/a1/Leiomyosarcoma_smooth_muscle_actin.jpg",
    "p63":    "https://upload.wikimedia.org/wikipedia/commons/9/91/Squamous_cell_carcinoma_p63.jpg",
    "CK5/6":  "https://upload.wikimedia.org/wikipedia/commons/9/9b/Squamous_cell_carcinoma_CK5_6.jpg",
    # NG2 / PDGFRβ open-license images are scarce; users can drop
    # locally-licensed images into app/assets/ihc_examples/ng2.jpg etc.
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="Re-download even if local file already exists.")
    p.add_argument("--marker", action="append",
                   help="Limit to specific marker(s); pass multiple times.")
    p.add_argument("--timeout", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    IHC_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    targets = list(_DEFAULT_URLS.items())
    if args.marker:
        keep = {m for m in args.marker}
        targets = [(k, v) for k, v in targets if k in keep]
        missing = keep - {k for k, _ in targets}
        if missing:
            print(f"WARNING: unknown marker(s): {sorted(missing)}", flush=True)

    if not targets:
        print("Nothing to download.")
        return

    try:
        import requests
    except ImportError:
        print("ERROR: `requests` not installed. Run `pip install requests`.")
        return

    print(f"Downloading {len(targets)} IHC examples → {IHC_ASSETS_DIR}", flush=True)
    headers = {
        # Wikimedia requires a UA; otherwise it serves an HTML 403 page.
        "User-Agent": "DATA3888-image-13-app/0.1 (academic research demo)"
    }
    n_ok, n_skip, n_fail = 0, 0, 0
    for name, url in targets:
        out = IHC_ASSETS_DIR / _safe_filename(name)
        if out.exists() and not args.force:
            print(f"  [skip] {name}: already exists at {out.relative_to(PROJECT_ROOT)}",
                  flush=True)
            n_skip += 1
            continue
        try:
            r = requests.get(url, headers=headers, timeout=args.timeout, stream=True)
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            if "image" not in ctype:
                print(f"  [FAIL] {name}: content-type={ctype!r} (not an image)",
                      flush=True)
                n_fail += 1
                continue
            with out.open("wb") as f:
                for chunk in r.iter_content(chunk_size=64 * 1024):
                    f.write(chunk)
            print(f"  [ ok ] {name}: {out.stat().st_size / 1024:.0f} KB → "
                  f"{out.relative_to(PROJECT_ROOT)}", flush=True)
            n_ok += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}", flush=True)
            n_fail += 1
    print()
    print(f"Done: {n_ok} downloaded, {n_skip} skipped, {n_fail} failed.")
    if n_fail:
        print("For failed markers, drop a JPEG by hand into "
              f"{IHC_ASSETS_DIR.relative_to(PROJECT_ROOT)} (filename pattern: <marker>.jpg).")


if __name__ == "__main__":
    main()
