"""CLI entry point for evaluating a flat 13-class checkpoint.

Mirrors pipeline/e2e/run_evaluation.py's output set:
  * Aggregate metrics (accuracy, macro/weighted F1, ECE, top-2 accuracy)
  * Flat 13-class confusion matrix + per-class P/R/F1 bars
  * Derived per-lineage metrics (mapping each flat class back to its lineage)
  * Per-lineage subtype F1+Accuracy bar chart  (one figure per lineage)
  * Per-lineage stacked-bar lineage routing diagnostic (Mac2 -> Stromal etc.)
  * Per-lineage subtype confusion matrices (filtered to GT lineage)
  * Reliability diagram + metrics summary bar chart
  * CAM overlays: ScoreCAM for ViT, GradCAM for ResNet (auto-picked)

Usage:
    python -m pipeline.flat.run_evaluation \\
        --weights saved_models/flat/vit_b128/best_checkpoint.pt \\
        --save-dir results/flat/vit_b128 \\
        [--model auto|vit|resnet] [--head auto|linear|mlp] [--cam-count 6]
"""
import argparse
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)

from pipeline.flat import config
from pipeline.flat.data_utils import build_flat_loaders
from pipeline.flat.gradcam import GradCAM, ScoreCAM, select_target_layer
from pipeline.flat.models import create_flat_model
from pipeline.lib.input_transforms import INPUT_MODES
from pipeline.lib.spatial_features import (
    build_combined_feature_lookup,
    build_spatial_feature_lookup,
)


# -------------------------------------------------------------------- args ---

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a flat 13-class cell classifier.")
    p.add_argument("--model", choices=["auto", "vit", "resnet"], default="auto")
    p.add_argument("--head", choices=["auto", "linear", "mlp"], default="auto")
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="Which held-out partition to evaluate on. 'test' is the unbiased final report; 'val' replicates training-time monitoring.")
    p.add_argument("--splits-dir", type=str, default=None,
                   help="Use exact stagewise split CSVs for fair flat-vs-stagewise comparison.")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--feature-set", choices=["auto", "none", "spatial", "spatial_shape"],
                   default="auto",
                   help="Metadata feature branch. auto infers feature dim from the checkpoint.")
    p.add_argument("--cbr-path", type=str, default="Data/metadata_code/cbr.csv")
    p.add_argument("--input-mode", choices=list(INPUT_MODES), default="full")
    p.add_argument("--tta", choices=["none", "hflip"], default="none",
                   help="Optional horizontal-flip test-time augmentation.")
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--cam-count", type=int, default=6,
                   help="Number of CAM samples to save (ScoreCAM for ViT, GradCAM for ResNet).")
    p.add_argument("--predictions-out", type=str, default=None,
                   help="If set, also dump per-cell (path, gt_flat, pred_flat) to this "
                        ".npz file. Used by scripts/agreement_from_npz.py for "
                        "cross-model agreement analysis.")
    return p.parse_args()


# ----------------------------------------- checkpoint inference helpers ---

def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for k in ("model_state", "state_dict", "model"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k]
    return payload


def _infer_model(state_dict):
    keys = state_dict.keys() if isinstance(state_dict, dict) else []
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder") for k in keys):
        return "vit"
    return "resnet"


def _infer_head(state_dict):
    if not isinstance(state_dict, dict):
        return "linear"
    for key in state_dict:
        if re.match(r"^classifier\.0\.weight$", key):
            return "mlp"
    return "linear"


def _infer_spatial_dim(state_dict) -> int:
    """Infer flat ResNet metadata-branch size from checkpoint keys."""
    if not isinstance(state_dict, dict):
        return 0
    weight = state_dict.get("spatial_encoder.0.weight")
    if weight is None:
        return 0
    return int(weight.shape[1])


def _resolve_feature_set(requested: str, spatial_dim: int) -> str:
    if requested != "auto":
        return requested
    if spatial_dim == 0:
        return "none"
    if spatial_dim == 5:
        return "spatial"
    if spatial_dim == 12:
        return "spatial_shape"
    raise ValueError(
        f"Cannot auto-map spatial_dim={spatial_dim}. "
        "Pass --feature-set spatial or spatial_shape explicitly."
    )


# ---------------------------------------- flat -> lineage label mapping ---

def _flat_to_lineage_array():
    """Return an int array of shape (FLAT_NUM_CLASSES,) mapping each flat label to its lineage idx."""
    arr = np.zeros(config.FLAT_NUM_CLASSES, dtype=np.int64)
    for lin_idx, lin_name in enumerate(config.LINEAGES):
        for sub_local_idx, _ in enumerate(config.SUBTYPE_MAP[lin_name]):
            flat = config.to_flat_label(lin_idx, sub_local_idx)
            arr[flat] = lin_idx
    return arr


# ------------------------------------------------------------- plotting ---

def _plot_confusion_matrix(cm, labels, output_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), max(7, len(labels) * 0.6)))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_bars(precision, recall, f1, supports, labels, output_path: Path, title: str):
    n = len(labels)
    x = np.arange(n)
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(10, n * 0.9), 5))
    ax.bar(x - w, precision, w, label="Precision", color="#42A5F5", alpha=0.85)
    ax.bar(x,     recall,    w, label="Recall",    color="#66BB6A", alpha=0.85)
    ax.bar(x + w, f1,        w, label="F1",        color="#FFA726", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(supports):
        ax.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform())
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_lineage_subtype_breakdown(
    lineage_targets, lineage_preds,
    flat_f1_per_class, flat_recall_per_class,
    output_dir: Path,
):
    """One figure per lineage: bar chart of [Lineage F1/Acc, then each subtype's F1/Acc].

    This is the per-lineage F1 and accuracy plot the user asked for.
    """
    n_lineages = len(config.LINEAGES)
    lin_f1 = f1_score(lineage_targets, lineage_preds,
                      labels=list(range(n_lineages)), average=None, zero_division=0)
    lin_acc = recall_score(lineage_targets, lineage_preds,
                           labels=list(range(n_lineages)), average=None, zero_division=0)

    bar_w = 0.35
    col_f1 = "#2196F3"
    col_acc = "#66BB6A"

    saved = []
    for lin_idx, lin_name in enumerate(config.LINEAGES):
        subtypes = config.SUBTYPE_MAP[lin_name]
        labels = ["Lineage"] + [s.replace("_", "\n") for s in subtypes]
        x = np.arange(len(labels), dtype=float)

        f1_vals = [lin_f1[lin_idx]] + [
            flat_f1_per_class[config.to_flat_label(lin_idx, i)]
            for i in range(len(subtypes))
        ]
        acc_vals = [lin_acc[lin_idx]] + [
            flat_recall_per_class[config.to_flat_label(lin_idx, i)]
            for i in range(len(subtypes))
        ]

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))
        b1 = ax.bar(x - bar_w / 2, f1_vals,  bar_w, label="F1",                 color=col_f1,  alpha=0.85)
        b2 = ax.bar(x + bar_w / 2, acc_vals, bar_w, label="Accuracy (Recall)",  color=col_acc, alpha=0.85)

        # Highlight the lineage-summary bar so it's visually separated from the subtype bars
        for bar in (b1[0], b2[0]):
            bar.set_edgecolor("#333333")
            bar.set_linewidth(2.0)

        for bar, val in list(zip(b1, f1_vals)) + list(zip(b2, acc_vals)):
            if val >= 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)

        ax.axvline(x=0.75, color="gray", linestyle="--", alpha=0.5, linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 1.25)
        ax.set_ylabel("Score")
        ax.set_title(
            f"{lin_name}   |   Lineage F1: {lin_f1[lin_idx]:.3f}   "
            f"Lineage Accuracy: {lin_acc[lin_idx]:.3f}",
            fontsize=11, fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)

        plt.tight_layout()
        fname = output_dir / f"lineage_subtype_breakdown_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname.name)
    return saved


def _plot_subtype_lineage_routing(
    lineage_targets, lineage_preds, subtype_targets_local,
    output_dir: Path,
):
    """One stacked-bar figure per (true) lineage: x-axis = subtypes within lineage,
    bars stacked by predicted lineage. Mirrors baseline's lineage-routing diagnostic.
    """
    palette = ["#E53935", "#1E88E5", "#43A047"]
    n_lineages = len(config.LINEAGES)
    saved = []
    for lin_idx, lin_name in enumerate(config.LINEAGES):
        subtypes = config.SUBTYPE_MAP[lin_name]
        rows = []
        for sub_local_idx, sub_name in enumerate(subtypes):
            mask = (lineage_targets == lin_idx) & (subtype_targets_local == sub_local_idx)
            n = int(mask.sum())
            if n == 0:
                continue
            preds = lineage_preds[mask]
            dist = [float((preds == k).sum()) / n for k in range(n_lineages)]
            rows.append((sub_name, n, dist))
        if not rows:
            continue

        names = [r[0] for r in rows]
        supports = [r[1] for r in rows]
        dist = np.array([r[2] for r in rows])

        fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.1), 5))
        x = np.arange(len(names))
        bottom = np.zeros(len(names))
        for k in range(n_lineages):
            color = palette[k] if k < len(palette) else "#888888"
            ax.bar(x, dist[:, k], bottom=bottom, color=color, alpha=0.85,
                   label=f"Predicted {config.LINEAGES[k]}", edgecolor="white")
            bottom += dist[:, k]

        for i, sup in enumerate(supports):
            ax.text(i, 1.02, f"n={sup}", ha="center", va="bottom", fontsize=8, color="black")
            recall = dist[i, lin_idx]
            ax.text(i, recall / 2, f"{recall:.2f}", ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=9)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("Predicted lineage fraction (per GT subtype)")
        ax.set_title(f"Lineage prediction breakdown for GT {lin_name} subtypes")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fname = output_dir / f"lineage_breakdown_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname.name)
    return saved


def _plot_reliability(probs: np.ndarray, targets: np.ndarray, output_path: Path, n_bins: int = 10):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0

    bin_acc = np.full(n_bins, np.nan)
    bin_conf = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        bin_counts[i] = int(mask.sum())
        if mask.any():
            bin_acc[i] = accuracies[mask].mean()
            bin_conf[i] = confidences[mask].mean()

    # ECE for the title
    n_total = len(confidences)
    nz = bin_counts > 0
    ece = float(((bin_counts[nz] / n_total) * np.abs(bin_acc[nz] - bin_conf[nz])).sum())
    overall_acc = accuracies.mean()
    overall_conf = confidences.mean()

    fig, (ax, ax_hist) = plt.subplots(
        2, 1, figsize=(9, 7),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration", linewidth=1.5)

    # Reliability gap bars (where accuracy differs from confidence): drawn under the lines
    for i in range(n_bins):
        if bin_counts[i] == 0:
            continue
        bottom = min(bin_acc[i], bin_conf[i])
        height = abs(bin_acc[i] - bin_conf[i])
        ax.bar(bin_centers[i], height, bottom=bottom, width=1.0 / n_bins * 0.9,
               color="#FFCDD2", alpha=0.5, edgecolor="none", zorder=0)

    # Lines only across non-empty bins (no spurious cliff to zero on empty bins)
    valid = ~np.isnan(bin_acc)
    ax.plot(bin_centers[valid], bin_acc[valid],  marker="o", label="Accuracy",   color="#1E88E5", zorder=3)
    ax.plot(bin_centers[valid], bin_conf[valid], marker="s", label="Confidence", color="#FB8C00", zorder=2)

    # Annotate sample count above each non-empty bin
    for i in range(n_bins):
        if bin_counts[i] > 0:
            ax.text(bin_centers[i], 1.02, f"n={bin_counts[i]}",
                    ha="center", va="bottom", fontsize=7, color="#555555", rotation=0)

    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Accuracy")
    ax.set_title(
        f"Reliability diagram (flat 13-class)   |   "
        f"ECE = {ece:.3f}   acc = {overall_acc:.3f}   conf = {overall_conf:.3f}"
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    # Bottom panel: bin sample-count histogram so you can see how confident the model usually is
    ax_hist.bar(bin_centers, bin_counts, width=1.0 / n_bins * 0.9,
                color="#90A4AE", alpha=0.85, edgecolor="white")
    for i, c in enumerate(bin_counts):
        if c > 0:
            ax_hist.text(bin_centers[i], c, f"{c}", ha="center", va="bottom", fontsize=7, color="#333333")
    ax_hist.set_xlim(0, 1)
    ax_hist.set_xlabel("Confidence")
    ax_hist.set_ylabel("# samples")
    ax_hist.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_metrics_summary(metrics: dict, model_name: str, output_path: Path):
    colors = ["#2196F3", "#FFA726", "#FFA726", "#4CAF50", "#4CAF50", "#E53935"]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                  color=colors[: len(metrics)], alpha=0.85, width=0.6, edgecolor="white")
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(f"Flat 13-class evaluation summary - {model_name.upper()}")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() > 0:
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / len(targets)) * abs(bin_conf - bin_acc)
    return float(ece)


def _overlay_cam(image_path: str, cam_map: np.ndarray, image_size: int, alpha: float = 0.4):
    image = Image.open(image_path).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    heatmap = plt.get_cmap("jet")(cam_map)
    heatmap = Image.fromarray((heatmap[:, :, :3] * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    return Image.blend(image, heatmap, alpha=alpha)


# --------------------------------------------------------------- main ---

def main():
    args = parse_args()
    start_time = time.time()

    output_dir = Path(args.save_dir) if args.save_dir else config.PLOT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_dir = output_dir / "cams"
    cam_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    payload = torch.load(weights_path, map_location=config.DEVICE)
    state_dict = _extract_state_dict(payload)

    inferred_model = _infer_model(state_dict)
    inferred_head = _infer_head(state_dict)
    inferred_spatial_dim = _infer_spatial_dim(state_dict)
    resolved_model = inferred_model if args.model == "auto" else args.model
    resolved_head = inferred_head if args.head == "auto" else args.head
    resolved_feature_set = _resolve_feature_set(args.feature_set, inferred_spatial_dim)

    spatial_lookup = None
    spatial_dim = 0
    if resolved_feature_set != "none":
        if resolved_model != "resnet":
            raise ValueError("--feature-set is only supported for flat ResNet checkpoints.")
        cbr_path = Path(args.cbr_path)
        spatial_lookup = (
            build_combined_feature_lookup(cbr_path)
            if resolved_feature_set == "spatial_shape"
            else build_spatial_feature_lookup(cbr_path)
        )
        spatial_dim = len(next(iter(spatial_lookup.values()))) if spatial_lookup else inferred_spatial_dim
        if inferred_spatial_dim and spatial_dim != inferred_spatial_dim:
            raise ValueError(
                f"Checkpoint expects spatial_dim={inferred_spatial_dim}, "
                f"but --feature-set {resolved_feature_set!r} produced {spatial_dim} dims."
            )

    print(f"Evaluating flat model={resolved_model}, head={resolved_head}, weights={weights_path}",
          flush=True)
    print(
        f"Eval config: split={args.split}, splits_dir={args.splits_dir or 'internal'}, "
        f"feature_set={resolved_feature_set}, spatial_dim={spatial_dim}, "
        f"input_mode={args.input_mode}, tta={args.tta}",
        flush=True,
    )

    _, val_loader, test_loader, _ = build_flat_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
        splits_dir=args.splits_dir,
        spatial_lookup=spatial_lookup,
        spatial_dim=spatial_dim,
        input_mode=args.input_mode,
    )
    val_loader = test_loader if args.split == "test" else val_loader
    val_dataset = val_loader.dataset
    print(f"Eval batches ({args.split}): {len(val_loader)}", flush=True)

    model = create_flat_model(
        resolved_model,
        num_classes=config.FLAT_NUM_CLASSES,
        mlp_head=(resolved_head == "mlp"),
        spatial_dim=spatial_dim,
    ).to(config.DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded onto {config.DEVICE}", flush=True)

    # ---------------------- forward pass ----------------------
    all_logits = []
    all_targets = []
    images_for_cam = []
    cam_sample_paths = []

    with torch.no_grad():
        for step, batch in enumerate(val_loader, start=1):
            if len(batch) == 2:
                images, labels = batch
                spatial = None
            else:
                images, spatial, labels = batch
            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            spatial = spatial.to(config.DEVICE) if spatial is not None else None
            logits = model(images, spatial=spatial)
            if args.tta == "hflip":
                logits_flip = model(torch.flip(images, dims=[3]), spatial=spatial)
                logits = 0.5 * (logits + logits_flip)
            all_logits.append(logits.cpu())
            all_targets.extend(labels.cpu().tolist())

            # Cache the first cam_count images for CAM later (raw normalised tensors).
            if len(images_for_cam) < args.cam_count:
                take = max(0, args.cam_count - len(images_for_cam))
                images_for_cam.extend(images[:take].cpu())
                start_idx = (step - 1) * args.batch_size
                cam_sample_paths.extend(
                    [path for path, _ in val_dataset.samples[start_idx : start_idx + take]]
                )

            if step % 25 == 0 or step == len(val_loader):
                print(f"  eval batch {step}/{len(val_loader)} | elapsed={time.time()-start_time:.1f}s",
                      flush=True)

    logits = torch.cat(all_logits, dim=0).numpy()
    targets = np.array(all_targets)
    preds = logits.argmax(axis=1)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)

    # ---------------------- optional per-cell prediction dump ----------------------
    if args.predictions_out:
        sample_paths = [str(p) for p, _ in val_dataset.samples]
        if len(sample_paths) != len(preds):
            print(f"WARNING: dataset samples ({len(sample_paths)}) != preds "
                  f"({len(preds)}); skipping predictions dump.")
        else:
            out_path = Path(args.predictions_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_path,
                     paths=np.array(sample_paths, dtype=object),
                     gt=targets.astype(np.int64),
                     preds=preds.astype(np.int64))
            print(f"Saved per-cell predictions → {out_path}")

    # ---------------------- aggregate metrics ----------------------
    labels_list = list(range(config.FLAT_NUM_CLASSES))
    accuracy = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, labels=labels_list, average="macro", zero_division=0)
    weighted_f1 = f1_score(targets, preds, labels=labels_list, average="weighted", zero_division=0)
    balanced_acc = balanced_accuracy_score(targets, preds)
    top2_acc = top_k_accuracy_score(targets, probs, k=2, labels=labels_list)
    ece = _expected_calibration_error(probs, targets)

    precision_per = precision_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    recall_per = recall_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    f1_per = f1_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    supports = [int((targets == c).sum()) for c in labels_list]

    # ---------------------- derived lineage-level metrics ----------------------
    flat_to_lin = _flat_to_lineage_array()
    lineage_targets = flat_to_lin[targets]
    lineage_preds = flat_to_lin[preds]
    n_lineages = len(config.LINEAGES)

    lin_acc = accuracy_score(lineage_targets, lineage_preds)
    lin_macro_f1 = f1_score(lineage_targets, lineage_preds,
                            labels=list(range(n_lineages)), average="macro", zero_division=0)
    lin_balanced = balanced_accuracy_score(lineage_targets, lineage_preds)

    # subtype_targets_local: which subtype within its true lineage (0-based)
    offset_per_class = np.array([
        sum(len(config.SUBTYPE_MAP[config.LINEAGES[j]]) for j in range(flat_to_lin[c]))
        for c in labels_list
    ], dtype=np.int64)
    subtype_targets_local = targets - offset_per_class[targets]

    # ---------------------- console summary ----------------------
    print("\nFlat 13-class evaluation results")
    print("--------------------------------")
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Macro F1           : {macro_f1:.4f}")
    print(f"Weighted F1        : {weighted_f1:.4f}")
    print(f"Balanced accuracy  : {balanced_acc:.4f}")
    print(f"Top-2 accuracy     : {top2_acc:.4f}")
    print(f"ECE                : {ece:.4f}")
    print(f"Lineage accuracy   : {lin_acc:.4f}")
    print(f"Lineage macro F1   : {lin_macro_f1:.4f}")
    print(f"Lineage balanced   : {lin_balanced:.4f}")
    print()
    print(f"{'Class':<25s}  {'support':>8s}  {'P':>6s}  {'R':>6s}  {'F1':>6s}")
    for c, name in enumerate(config.FLAT_CLASS_NAMES):
        print(f"{name:<25s}  {supports[c]:>8d}  "
              f"{precision_per[c]:>6.3f}  {recall_per[c]:>6.3f}  {f1_per[c]:>6.3f}")

    # ---------------------- plots ----------------------
    # Flat confusion matrix
    cm = sk_confusion_matrix(targets, preds, labels=labels_list)
    _plot_confusion_matrix(cm, config.FLAT_CLASS_NAMES,
                           output_dir / "confusion_flat.png",
                           title=f"Flat 13-class confusion matrix ({resolved_model})")
    print(f"Saved {output_dir / 'confusion_flat.png'}", flush=True)

    # Per-class P/R/F1 bars
    _plot_per_class_bars(precision_per, recall_per, f1_per, supports, config.FLAT_CLASS_NAMES,
                         output_dir / "per_class_metrics_flat.png",
                         "Flat 13-class per-class metrics (Precision / Recall / F1)")
    print(f"Saved {output_dir / 'per_class_metrics_flat.png'}", flush=True)

    # Lineage confusion matrix (3x3)
    cm_lin = sk_confusion_matrix(lineage_targets, lineage_preds, labels=list(range(n_lineages)))
    _plot_confusion_matrix(cm_lin, config.LINEAGES,
                           output_dir / "confusion_lineage.png",
                           title="Derived lineage confusion matrix (from flat predictions)")
    print(f"Saved {output_dir / 'confusion_lineage.png'}", flush=True)

    # Per-lineage subtype confusion matrices
    for lin_idx, lin_name in enumerate(config.LINEAGES):
        subtypes = config.SUBTYPE_MAP[lin_name]
        n_sub = len(subtypes)
        mask = lineage_targets == lin_idx
        if mask.sum() == 0:
            continue
        tgt_local = subtype_targets_local[mask]
        # For predictions: take flat preds restricted to those of THIS lineage's flat range,
        # then convert to local index. Cross-lineage predictions are tagged to a sentinel
        # (we group them under a single "other" cell at index n_sub).
        preds_in_mask = preds[mask]
        local_preds = []
        for p in preds_in_mask:
            if flat_to_lin[p] == lin_idx:
                # in-lineage prediction → local index
                base = sum(len(config.SUBTYPE_MAP[config.LINEAGES[j]]) for j in range(lin_idx))
                local_preds.append(int(p - base))
            else:
                local_preds.append(n_sub)  # "other-lineage"
        local_preds = np.array(local_preds)
        labels_local = list(range(n_sub + 1))
        cm_sub = sk_confusion_matrix(tgt_local, local_preds, labels=labels_local)
        # Drop the "other-lineage" row at the bottom but keep the column to communicate routing-out.
        cm_sub_view = cm_sub[:n_sub, :]
        col_labels = subtypes + ["Other lineage"]
        row_labels = subtypes
        fig, ax = plt.subplots(figsize=(max(5, (n_sub + 1) * 1.4), max(4, n_sub * 1.2)))
        im = ax.imshow(cm_sub_view, cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(n_sub + 1),
            yticks=np.arange(n_sub),
            xticklabels=col_labels,
            yticklabels=row_labels,
            ylabel="True label (within {})".format(lin_name),
            xlabel="Predicted label",
            title=f"{lin_name} subtype confusion matrix (flat)",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh = cm_sub_view.max() / 2.0 if cm_sub_view.max() > 0 else 1
        for i in range(cm_sub_view.shape[0]):
            for j in range(cm_sub_view.shape[1]):
                ax.text(j, i, format(cm_sub_view[i, j], "d"), ha="center", va="center",
                        color="white" if cm_sub_view[i, j] > thresh else "black", fontsize=9)
        plt.tight_layout()
        fname = output_dir / f"confusion_subtype_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname.name}", flush=True)

    # Per-lineage subtype F1+Accuracy bar chart (THE requested plot)
    saved_breakdowns = _plot_lineage_subtype_breakdown(
        lineage_targets, lineage_preds, f1_per, recall_per, output_dir,
    )
    for fname in saved_breakdowns:
        print(f"Saved {fname}", flush=True)

    # Per-lineage stacked-bar routing diagnostic
    saved_routing = _plot_subtype_lineage_routing(
        lineage_targets, lineage_preds, subtype_targets_local, output_dir,
    )
    for fname in saved_routing:
        print(f"Saved {fname}", flush=True)

    # Reliability diagram
    _plot_reliability(probs, targets, output_dir / "reliability_diagram.png")
    print(f"Saved {output_dir / 'reliability_diagram.png'}", flush=True)

    # Metrics summary bar chart
    summary_metrics = {
        "Accuracy":           accuracy,
        "Macro F1":           macro_f1,
        "Weighted F1":        weighted_f1,
        "Lineage Acc":        lin_acc,
        "Lineage Macro F1":   lin_macro_f1,
        "ECE":                ece,
    }
    _plot_metrics_summary(summary_metrics, resolved_model, output_dir / "metrics_summary.png")
    print(f"Saved {output_dir / 'metrics_summary.png'}", flush=True)

    # ---------------------- CAM ----------------------
    if spatial_dim > 0 and args.cam_count > 0:
        print("Skipping CAM because this checkpoint uses a metadata/spatial branch.", flush=True)
    elif args.cam_count > 0 and len(images_for_cam) > 0:
        cam_kind = "ScoreCAM" if resolved_model == "vit" else "GradCAM"
        print(f"Generating {cam_kind} ({len(images_for_cam)} images collected)...", flush=True)
        try:
            target_layer = select_target_layer(model, resolved_model)
            cam_obj = ScoreCAM(model, target_layer) if resolved_model == "vit" \
                else GradCAM(model, target_layer)
            saved_cam = 0
            for idx in range(min(args.cam_count, len(images_for_cam))):
                try:
                    cam_map, target_class = cam_obj(
                        images_for_cam[idx].unsqueeze(0).to(config.DEVICE)
                    )
                    raw_path = cam_sample_paths[idx]
                    overlay = _overlay_cam(raw_path, cam_map, config.IMAGE_SIZE)
                    orig = Image.open(raw_path).convert("RGB").resize(
                        (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.BILINEAR
                    )
                    combined = Image.new("RGB", (orig.width * 2 + 10, orig.height), (255, 255, 255))
                    combined.paste(orig, (0, 0))
                    combined.paste(overlay, (orig.width + 10, 0))
                    pred_name = config.FLAT_CLASS_NAMES[target_class]
                    fname = cam_dir / f"{cam_kind.lower()}_{resolved_model}_{idx+1}_{pred_name}.png"
                    combined.save(fname)
                    saved_cam += 1
                    print(f"  {cam_kind} {idx+1}/{min(args.cam_count, len(images_for_cam))} -> {fname.name}",
                          flush=True)
                except Exception as cam_err:
                    print(f"  {cam_kind} {idx+1} failed: {cam_err}", flush=True)
            cam_obj.release()
            print(f"{cam_kind} done: {saved_cam} images saved to {cam_dir}", flush=True)
        except Exception as setup_err:
            print(f"  {cam_kind} setup failed: {setup_err}", flush=True)

    # ---------------------- summary text ----------------------
    summary_path = output_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("Flat 13-class evaluation\n")
        fp.write(f"weights: {weights_path}\n")
        fp.write(f"model: {resolved_model}, head: {resolved_head}\n\n")
        fp.write(f"split: {args.split}\n")
        fp.write(f"splits_dir: {args.splits_dir}\n")
        fp.write(f"feature_set: {resolved_feature_set}\n")
        fp.write(f"spatial_dim: {spatial_dim}\n")
        fp.write(f"input_mode: {args.input_mode}\n")
        fp.write(f"tta: {args.tta}\n\n")
        fp.write("Aggregate metrics:\n")
        fp.write(f"accuracy: {accuracy}\n")
        fp.write(f"macro_f1: {macro_f1}\n")
        fp.write(f"weighted_f1: {weighted_f1}\n")
        fp.write(f"balanced_accuracy: {balanced_acc}\n")
        fp.write(f"top2_accuracy: {top2_acc}\n")
        fp.write(f"ece: {ece}\n\n")
        fp.write("Derived lineage-level metrics (from flat predictions):\n")
        fp.write(f"lineage_accuracy: {lin_acc}\n")
        fp.write(f"lineage_macro_f1: {lin_macro_f1}\n")
        fp.write(f"lineage_balanced_accuracy: {lin_balanced}\n\n")
        fp.write("Per-class metrics:\n")
        fp.write("class_name,support,precision,recall,f1\n")
        for c, name in enumerate(config.FLAT_CLASS_NAMES):
            fp.write(f"{name},{supports[c]},{precision_per[c]},{recall_per[c]},{f1_per[c]}\n")
        fp.write("\nConfusion matrix (rows=true, cols=predicted):\n")
        fp.write("," + ",".join(config.FLAT_CLASS_NAMES) + "\n")
        for i, name in enumerate(config.FLAT_CLASS_NAMES):
            fp.write(name + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")
        fp.write("\nLineage confusion matrix (rows=true, cols=predicted):\n")
        fp.write("," + ",".join(config.LINEAGES) + "\n")
        for i, lin_name in enumerate(config.LINEAGES):
            fp.write(lin_name + "," + ",".join(str(int(v)) for v in cm_lin[i]) + "\n")
    print(f"Saved {summary_path}", flush=True)
    print(f"\nEvaluation finished in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
