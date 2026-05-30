"""True pixel baseline: sklearn LogisticRegression on flattened cell crops.

No learned vision encoder. Image → (optional) bilinear resize to pool_size² → /255 →
flatten → 13-class multinomial logistic regression. Predictions are mapped back
into the hierarchical (lineage, subtype) representation so metrics are directly
comparable to ResNet / ViT / Phikon runs from `pipeline/e2e/run_evaluation.py`.

Uses the project's spatial split logic so train/val/test partitions match the
other baselines exactly. Default pool size = 32 (3*32*32 = 3072 features), which
gives sklearn ~50k * 3072 ≈ 600 MB in RAM and finishes in well under a minute on
this dataset. Set --pool-size to 224 to fully honor "no downsampling", but that
needs ~30 GB RAM and won't fit on a typical workstation — use --pool-size 64 or
larger if you want a less-aggressive downsample.

Usage:
    python scripts/baseline_pixel_sklearn.py --pool-size 32 --save-dir results/pixel_baseline
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

# Make `pipeline` importable when run as `python scripts/baseline_pixel_sklearn.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from pipeline.lib import config  # noqa: E402
from pipeline.lib.data_utils import (  # noqa: E402
    _collect_samples, _split_indices_spatial, _split_indices_random,
)
from pipeline.lib.evaluation.metrics import _subtype_offsets, _global_to_lineage_local  # noqa: E402
from pipeline.lib.evaluation.visualization import plot_confusion_matrix  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Flat-pixel sklearn baseline.")
    p.add_argument("--pool-size", type=int, default=32,
                   help="Resize each crop to pool_size × pool_size before flattening. "
                        "Default 32 → 3072 features (CIFAR-style). Use 64 or 128 for "
                        "a less aggressive downsample; 224 = no downsampling (needs ~30 GB RAM).")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42,
                   help="Must match the seed used by other baselines (default 42 in build_loaders).")
    p.add_argument("--max-iter", type=int, default=200, help="LogisticRegression max_iter.")
    p.add_argument("--C", type=float, default=1.0, help="Inverse L2 strength for LogisticRegression.")
    p.add_argument("--save-dir", type=str, default="results/pixel_baseline")
    p.add_argument("--include-hybrid", action="store_true")
    return p.parse_args()


def _load_features(samples, pool_size: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Load all images, resize, flatten. Returns (X, y_flat).

    y_flat is the 13-class index = lineage_offset + local_subtype_idx.
    """
    offsets, total = _subtype_offsets()
    n = len(samples)
    d = 3 * pool_size * pool_size
    X = np.empty((n, d), dtype=np.float32)
    y = np.empty(n, dtype=np.int64)
    t0 = time.time()
    for i, (path, lin_idx, sub_local) in enumerate(samples):
        img = Image.open(path).convert("RGB").resize((pool_size, pool_size), Image.BILINEAR)
        X[i] = np.asarray(img, dtype=np.float32).reshape(-1) / 255.0
        y[i] = offsets[lin_idx] + sub_local
        if (i + 1) % 5000 == 0 or i + 1 == n:
            print(f"  [{label}] loaded {i+1}/{n} ({(i+1)/(time.time()-t0):.0f} img/s)", flush=True)
    return X, y


def _flat_to_local_targets(y_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `offsets[lin] + sub` — recover (lineage_idx, local_subtype_idx)."""
    return _global_to_lineage_local(y_flat)


def _per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return f1_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)


def _expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE on the top-1 confidence."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def main():
    args = parse_args()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Force stdout to utf-8 so Unicode arrows etc. print on Windows cp936.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    print("=== Flat-pixel sklearn baseline ===", flush=True)
    print(f"pool_size={args.pool_size}  ->  {3*args.pool_size**2} features per sample", flush=True)
    print(f"save_dir={out_dir}", flush=True)

    # ---- Build the same train/val/test split the other baselines use. ----
    import random as pyrandom
    samples = _collect_samples(config.DATA_ROOT, include_hybrid=args.include_hybrid)
    pyrandom.seed(args.seed)
    samples = pyrandom.sample(samples, len(samples))
    print(f"Collected {len(samples)} samples from {config.DATA_ROOT}", flush=True)

    if args.split_mode == "spatial":
        metadata_root = (
            Path(args.metadata_dir) if args.metadata_dir else (config.DATA_ROOT / "metadata_code")
        )
        train_idx, val_idx, test_idx, _ = _split_indices_spatial(
            samples, train_fraction=0.7, val_fraction=0.15,
            seed=args.seed, metadata_dir=metadata_root, tile_size=args.spatial_tile_size,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction=0.7, val_fraction=0.15, seed=args.seed,
        )
    print(f"Split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]
    test_samples  = [samples[i] for i in test_idx]

    # ---- Load features. ----
    print(f"\nLoading features (resize to {args.pool_size}x{args.pool_size}, flatten, /255)...", flush=True)
    t0 = time.time()
    X_train, y_train = _load_features(train_samples, args.pool_size, "train")
    X_val,   y_val   = _load_features(val_samples,   args.pool_size, "val")
    X_test,  y_test  = _load_features(test_samples,  args.pool_size, "test")
    print(f"Feature load took {time.time()-t0:.1f}s. "
          f"X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}", flush=True)

    n_classes = sum(len(config.SUBTYPE_MAP[l]) for l in config.LINEAGES)

    # ---- Fit. ----
    print(f"\nFitting LogisticRegression(C={args.C}, max_iter={args.max_iter}, "
          f"solver=lbfgs, multinomial)...", flush=True)
    t0 = time.time()
    clf = LogisticRegression(
        C=args.C,
        max_iter=args.max_iter,
        solver="lbfgs",
        n_jobs=-1,
        verbose=1,
    )
    clf.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Fit done in {fit_time:.1f}s. n_iter={clf.n_iter_}", flush=True)

    # ---- Evaluate on val and test. ----
    results = {"pool_size": args.pool_size, "fit_time_s": fit_time, "n_iter": int(clf.n_iter_[0])}
    for split_name, X_split, y_split in [("val", X_val, y_val), ("test", X_test, y_test)]:
        print(f"\n--- {split_name.upper()} metrics ---", flush=True)
        # Align class columns to global 13-class space (clf may have missed classes in train).
        probs_full = np.zeros((X_split.shape[0], n_classes), dtype=np.float64)
        probs_partial = clf.predict_proba(X_split)
        for j, c in enumerate(clf.classes_):
            probs_full[:, int(c)] = probs_partial[:, j]
        preds_flat = probs_full.argmax(axis=1)

        lin_preds, sub_preds_local = _flat_to_local_targets(preds_flat)
        lin_targets, sub_targets_local = _flat_to_local_targets(y_split)

        lin_macro_f1 = f1_score(lin_targets, lin_preds, average="macro", zero_division=0)
        lin_bal_acc  = balanced_accuracy_score(lin_targets, lin_preds)
        subtype_macro_f1 = f1_score(y_split, preds_flat,
                                    labels=list(range(n_classes)),
                                    average="macro", zero_division=0)
        # Hierarchical accuracy: lineage AND subtype both correct.
        hier_acc = float(np.mean((lin_preds == lin_targets) & (sub_preds_local == sub_targets_local)))
        lin_acc  = float(np.mean(lin_preds == lin_targets))
        sub_acc  = float(np.mean(preds_flat == y_split))

        # Lineage logits ≈ aggregate flat probabilities into 3 lineage buckets.
        offsets, _ = _subtype_offsets()
        lineage_probs = np.zeros((X_split.shape[0], len(config.LINEAGES)), dtype=np.float64)
        for lin_idx, lin_name in enumerate(config.LINEAGES):
            start = offsets[lin_idx]
            end = start + len(config.SUBTYPE_MAP[lin_name])
            lineage_probs[:, lin_idx] = probs_full[:, start:end].sum(axis=1)
        ece = _expected_calibration_error(lineage_probs, lin_targets)
        top2_idx = np.argsort(-lineage_probs, axis=1)[:, :2]
        top2 = float(np.mean([lin_targets[i] in top2_idx[i] for i in range(len(lin_targets))]))

        msg = (
            f"  Lineage macro F1: {lin_macro_f1:.4f}\n"
            f"  Lineage balanced accuracy: {lin_bal_acc:.4f}\n"
            f"  Lineage top-2 accuracy: {top2:.4f}\n"
            f"  Subtype (13-class) macro F1: {subtype_macro_f1:.4f}\n"
            f"  Hierarchical accuracy: {hier_acc:.4f}\n"
            f"  Lineage acc: {lin_acc:.4f}  |  Subtype acc: {sub_acc:.4f}\n"
            f"  ECE (lineage): {ece:.4f}"
        )
        print(msg, flush=True)

        # Save confusion matrices.
        fig = plot_confusion_matrix(lin_targets, lin_preds, config.LINEAGES,
                                    title=f"Pixel baseline — Lineage CM ({split_name})")
        fig.savefig(out_dir / f"confusion_lineage_{split_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Per-class F1 bar chart.
        f1_per_class = _per_class_f1(y_split, preds_flat, n_classes)
        flat_names = [s for lin in config.LINEAGES for s in config.SUBTYPE_MAP[lin]]
        fig2, ax2 = plt.subplots(figsize=(max(9, n_classes * 1.0), 4.5))
        bars = ax2.bar(np.arange(n_classes), f1_per_class, color="#FFA726",
                       alpha=0.85, edgecolor="white")
        for b, v in zip(bars, f1_per_class):
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(np.arange(n_classes))
        ax2.set_xticklabels(flat_names, rotation=30, ha="right", fontsize=9)
        ax2.set_ylim(0, max(1.05, f1_per_class.max() + 0.1))
        ax2.set_ylabel("F1")
        ax2.set_title(f"Pixel baseline — per-class F1 ({split_name})")
        ax2.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig2.savefig(out_dir / f"f1_per_class_{split_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig2)

        # 13-class confusion matrix.
        cm = confusion_matrix(y_split, preds_flat, labels=list(range(n_classes)))
        fig3, ax3 = plt.subplots(figsize=(max(8, n_classes*0.7), max(7, n_classes*0.6)))
        im = ax3.imshow(cm, cmap=plt.cm.Blues, interpolation="nearest")
        fig3.colorbar(im, ax=ax3)
        ax3.set_xticks(np.arange(n_classes))
        ax3.set_yticks(np.arange(n_classes))
        ax3.set_xticklabels(flat_names, rotation=45, ha="right", fontsize=8)
        ax3.set_yticklabels(flat_names, fontsize=8)
        ax3.set_xlabel("Predicted")
        ax3.set_ylabel("True")
        ax3.set_title(f"Pixel baseline — 13-class CM ({split_name})")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1
        for i in range(n_classes):
            for j in range(n_classes):
                ax3.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                         color="white" if cm[i, j] > thresh else "black")
        plt.tight_layout()
        fig3.savefig(out_dir / f"confusion_13class_{split_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig3)

        results[split_name] = {
            "lineage_macro_f1": float(lin_macro_f1),
            "lineage_balanced_accuracy": float(lin_bal_acc),
            "lineage_top2_accuracy": float(top2),
            "subtype_macro_f1": float(subtype_macro_f1),
            "hierarchical_accuracy": float(hier_acc),
            "lineage_acc": float(lin_acc),
            "subtype_acc": float(sub_acc),
            "ece_lineage": float(ece),
            "f1_per_class": [float(x) for x in f1_per_class],
            "subtype_names": flat_names,
        }

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics to {out_dir/'summary.json'}", flush=True)
    print(f"Saved confusion matrices + per-class F1 plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
