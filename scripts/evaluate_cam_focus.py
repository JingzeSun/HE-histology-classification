"""Quantify CAM central focus rate to test the tutor's critique
"the heatmap is not in the middle".

Each test patch is 100×100 px around a target cell, resized to 224×224
before the model. The classification target is the cell at the centre of
the patch. A well-behaved CAM should put most of its weight on the central
~50×50 region (which actually corresponds to the target cell at our
resolution).

central_focus_rate(cam) = sum(cam[centre_window]) / sum(cam)
    - 1.0 = all heat in the centre (ideal)
    - chance baseline ≈ window_area / total_area = (50/224)^2 ≈ 0.05

Output (under --save-dir):
    summary.txt              — mean / std / quantiles + classification
    per_sample.csv           — one row per evaluated patch
    histogram.png            — distribution of focus rates
    examples_low.png         — 9-tile grid of lowest-focus CAMs (worst)
    examples_high.png        — 9-tile grid of highest-focus CAMs (best)

Usage (from project root):
    python -m scripts.evaluate_cam_focus \\
        --pipeline e2e --backbone phikon \\
        --test-csv pipeline/stagewise/splits/test.csv \\
        --data-root Data \\
        --n-samples 200 \\
        --save-dir results/findings/cam_focus_phikon
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

# Make the project root importable so the app + pipeline modules resolve.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from app.core.cam_helper import overlay_cam  # noqa: E402
from app.core.inference import get_predictor  # noqa: E402


def _central_focus_rate(cam: np.ndarray, central_radius: int) -> float:
    """cam: (H, W) in [0, 1]. Returns sum_central / sum_total in [0, 1].

    central_radius=25 with cam (224, 224) gives a 50×50 centre window —
    matches the original 100×100 source patch's centre at the upsampled
    resolution.
    """
    h, w = cam.shape
    cy, cx = h // 2, w // 2
    r = int(central_radius)
    central = cam[cy - r:cy + r, cx - r:cx + r]
    total = float(cam.sum())
    if total <= 0:
        return 0.0
    return float(central.sum() / total)


def _load_test_paths(csv_path: Path, data_root: Path, max_n: int) -> List[Path]:
    df = pd.read_csv(csv_path)
    excluded = {"Stromal_and_T_Cell_Hybrid", "T_Cell_and_Tumor_Hybrid"}
    df = df[~df["folder"].isin(excluded)].reset_index(drop=True)
    df["local_path"] = df.apply(lambda r: data_root / r["folder"] / r["filename"], axis=1)
    df = df[df["local_path"].map(lambda p: p.exists())].reset_index(drop=True)
    if len(df) == 0:
        raise FileNotFoundError(
            f"No usable images found under {data_root}; "
            "either the data is missing or the CSV columns drifted."
        )
    rng = np.random.default_rng(seed=3888)
    if len(df) > max_n:
        idx = rng.choice(len(df), size=max_n, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
    return df


def _save_examples_grid(rows: List[dict], save_path: Path, title: str):
    n = min(9, len(rows))
    if n == 0:
        return
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for ax, row in zip(axes.flat, rows[:n]):
        img = Image.open(row["path"]).convert("RGB")
        overlay = overlay_cam(img, row["cam"])
        ax.imshow(overlay)
        ax.set_title(
            f"{row['true_class']}\n"
            f"pred={row['pred_subtype']}  focus={row['focus']:.2f}",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pipeline", default="e2e",
                   help="Pipeline kind: e2e / stagewise / flat. Picks the predictor.")
    p.add_argument("--backbone", default="phikon",
                   help="Backbone to evaluate. Must match a registry entry.")
    p.add_argument("--test-csv", type=Path,
                   default=_PROJECT_ROOT / "pipeline" / "stagewise" / "splits" / "test.csv")
    p.add_argument("--data-root", type=Path, default=_PROJECT_ROOT / "Data")
    p.add_argument("--n-samples", type=int, default=200,
                   help="How many patches to score. ScoreCAM is ~5-15s per sample on CPU; "
                        "50-100 is enough for a stable mean, 200 gives a clean histogram.")
    p.add_argument("--central-radius", type=int, default=25,
                   help="Half-size of the centre window in CAM pixels (224×224 frame). "
                        "25 = 50×50 ≈ original 100×100 patch's centre at upsampled res.")
    p.add_argument("--save-dir", type=Path,
                   default=_PROJECT_ROOT / "results" / "findings" / "cam_focus")
    p.add_argument("--no-cam-warn", action="store_true",
                   help="Don't abort if the chosen predictor returns cam=None.")
    args = p.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building predictor: pipeline={args.pipeline} backbone={args.backbone}", flush=True)
    predictor = get_predictor(args.pipeline, args.backbone, use_mock=False)

    df = _load_test_paths(args.test_csv, args.data_root, args.n_samples)
    print(f"Selected {len(df)} test images.", flush=True)

    chance = (2 * args.central_radius / 224) ** 2
    print(f"Chance-baseline focus rate (uniform CAM): {chance:.3f}", flush=True)

    rows: List[dict] = []
    cam_missing = 0
    for i, row in df.iterrows():
        path = Path(row["local_path"])
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            print(f"  skip {path.name}: {exc}", flush=True)
            continue
        result = predictor.predict(image, with_cam=True)
        if result.cam is None:
            cam_missing += 1
            if not args.no_cam_warn:
                print(f"  cam=None on {path.name}; predictor likely doesn't compute CAM. "
                      f"Pass --no-cam-warn to silence and skip.", flush=True)
                if cam_missing >= 5:
                    raise RuntimeError(
                        "Predictor returned cam=None on multiple samples. "
                        "Either use a backbone that supports CAM (phikon / vit / resnet), "
                        "or pass --no-cam-warn."
                    )
            continue
        focus = _central_focus_rate(result.cam, args.central_radius)
        rows.append({
            "path": path,
            "true_class": row["class_name"],
            "pred_subtype": result.subtype_pred,
            "confidence": float(result.confidence),
            "focus": focus,
            "cam": result.cam,
        })
        if (i + 1) % 25 == 0:
            recent = [r["focus"] for r in rows[-25:]]
            print(f"  [{i+1}/{len(df)}] mean focus (last 25): {np.mean(recent):.3f}",
                  flush=True)

    if not rows:
        raise RuntimeError("No samples produced a CAM; nothing to summarise.")

    focuses = np.array([r["focus"] for r in rows], dtype=np.float64)
    summary = {
        "n": int(focuses.size),
        "mean": float(focuses.mean()),
        "std": float(focuses.std()),
        "median": float(np.median(focuses)),
        "p25": float(np.percentile(focuses, 25)),
        "p75": float(np.percentile(focuses, 75)),
        "min": float(focuses.min()),
        "max": float(focuses.max()),
        "chance_baseline": chance,
        "central_radius_px": args.central_radius,
        "central_window_size_px": 2 * args.central_radius,
        "cam_resolution_px": 224,
    }

    # Save per-sample CSV (drop the cam array — too big for CSV).
    per_sample_path = args.save_dir / "per_sample.csv"
    pd.DataFrame([{
        "path": str(r["path"]),
        "true_class": r["true_class"],
        "pred_subtype": r["pred_subtype"],
        "confidence": r["confidence"],
        "focus": r["focus"],
    } for r in rows]).to_csv(per_sample_path, index=False)

    # Histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(focuses, bins=30, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(chance, color="grey", linestyle="--", label=f"chance ({chance:.2f})")
    ax.axvline(focuses.mean(), color="red", linestyle="-", linewidth=2,
                label=f"mean ({focuses.mean():.2f})")
    ax.set_xlabel("Central focus rate (50×50 window)")
    ax.set_ylabel("Count")
    ax.set_title(f"CAM focus distribution — {args.pipeline}/{args.backbone}  (n={len(rows)})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(args.save_dir / "histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Examples (lowest 9 + highest 9)
    rows_sorted = sorted(rows, key=lambda r: r["focus"])
    _save_examples_grid(rows_sorted[:9],
                         args.save_dir / "examples_low.png",
                         f"Lowest focus rates (worst CAMs)  — chance={chance:.2f}")
    _save_examples_grid(list(reversed(rows_sorted))[:9],
                         args.save_dir / "examples_high.png",
                         f"Highest focus rates (best CAMs)")

    # Summary text
    verdict = (
        "CONCERNING — CAM mostly outside the centre, model may rely on context."
        if summary["mean"] < 0.20
        else "BORDERLINE — focus better than chance but not strong; "
             "report alongside specific high/low examples."
        if summary["mean"] < 0.40
        else "OK — CAM concentrates on the central cell as expected."
    )
    summary_text = (
        f"CAM Central Focus Rate Summary\n"
        f"================================\n"
        f"Predictor       : {args.pipeline} / {args.backbone}\n"
        f"Test CSV        : {args.test_csv}\n"
        f"N samples       : {summary['n']}\n"
        f"Centre window   : {summary['central_window_size_px']}×{summary['central_window_size_px']} "
        f"of {summary['cam_resolution_px']}×{summary['cam_resolution_px']}\n"
        f"Chance baseline : {summary['chance_baseline']:.4f}\n\n"
        f"Distribution:\n"
        f"  mean   : {summary['mean']:.4f}\n"
        f"  std    : {summary['std']:.4f}\n"
        f"  p25    : {summary['p25']:.4f}\n"
        f"  median : {summary['median']:.4f}\n"
        f"  p75    : {summary['p75']:.4f}\n"
        f"  min    : {summary['min']:.4f}\n"
        f"  max    : {summary['max']:.4f}\n\n"
        f"Verdict: {verdict}\n"
    )
    print("\n" + summary_text, flush=True)
    (args.save_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(f"Saved everything under {args.save_dir}", flush=True)


if __name__ == "__main__":
    main()
