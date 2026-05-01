import argparse
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix as sk_confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from pipeline.lib import config
from pipeline.lib.data_utils import build_loaders
from pipeline.lib.evaluation.gradcam import ScoreCAM, select_target_layer
from pipeline.lib.evaluation.metrics import (
    compute_lineage_metrics,
    compute_subtype_metrics,
    expected_calibration_error,
    hierarchical_accuracy_result,
    top_k_accuracy,
)
from pipeline.lib.evaluation.visualization import (
    overlay_cam_on_image,
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from .models import create_model


# ------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate hierarchical cell classifiers.")
    parser.add_argument("--model", choices=["auto", "vit", "mobilenet", "resnet"], default="auto", help="Backbone model to evaluate. Use 'auto' to infer from checkpoint.")
    parser.add_argument("--head", choices=["auto", "linear", "mlp"], default="auto", help="Subtype head architecture used when training the checkpoint.")
    parser.add_argument("--weights", type=str, required=True, help="Path to saved model weights.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for validation.")
    parser.add_argument("--split-mode", choices=["spatial", "random"], default="spatial", help="Validation split mode, should match training setup.")
    parser.add_argument("--spatial-tile-size", type=int, default=1024, help="Tile size used for spatial grouping when split mode is spatial.")
    parser.add_argument("--metadata-dir", type=str, default=None, help="Path to metadata folder containing cbr.csv (defaults to Data/metadata_code).")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save evaluation results.")
    parser.add_argument("--cam-count", type=int, default=6, help="Number of Grad-CAM samples to save.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on validation sample count for faster evaluation.")
    parser.add_argument("--hybrid", action="store_true", help="Evaluate including hybrid classes.")
    return parser.parse_args()


# ------------------------------------------------------------
# Checkpoint Loading & Inference
# ------------------------------------------------------------

def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
    return payload


def _infer_model_from_state_dict(state_dict):
    if not isinstance(state_dict, dict):
        return "resnet"
    keys = state_dict.keys()
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder") for k in keys):
        return "vit"
    if any(k.startswith("backbone.features.") for k in keys):
        return "mobilenet"
    return "resnet"


def _infer_head_from_state_dict(state_dict):
    if not isinstance(state_dict, dict):
        return "linear"
    for key in state_dict.keys():
        if re.match(r"^subtype_heads\.lineage_\d+\.0\.weight$", key):
            return "mlp"
    return "linear"


def _load_eval_weights(model, state_dict, weights_path: Path):
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Unsupported weights format in {weights_path}")

    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError as exc:
        msg = (
            f"Failed to load weights from {weights_path}. "
            "If this file is a training checkpoint container, pass --weights to best_checkpoint.pt or last_checkpoint.pt; "
            "if model head differs, set --head mlp/linear to match training. "
            "If this checkpoint was trained with an older model implementation, retrain or export a compatible state_dict."
        )
        raise RuntimeError(msg) from exc


def _plot_lineage_subtype_breakdown(
    lineage_targets, lineage_preds,
    subtype_f1_per_class, subtype_recall_per_class,
    lineages, output_dir,
):
    n_lineages = len(lineages)
    lin_f1 = f1_score(lineage_targets, lineage_preds, labels=list(range(n_lineages)), average=None, zero_division=0)
    lin_acc = recall_score(lineage_targets, lineage_preds, labels=list(range(n_lineages)), average=None, zero_division=0)

    offsets = []
    running = 0
    for lin in lineages:
        offsets.append(running)
        running += len(config.SUBTYPE_MAP[lin])

    bar_w = 0.35
    col_f1 = "#2196F3"
    col_acc = "#66BB6A"

    saved = []
    for lin_idx, lin_name in enumerate(lineages):
        subtypes = config.SUBTYPE_MAP[lin_name]
        off = offsets[lin_idx]

        labels = ["Lineage"] + [s.replace("_", "\n") for s in subtypes]
        x = np.arange(len(labels), dtype=float)

        f1_vals = [lin_f1[lin_idx]] + [subtype_f1_per_class[off + i] for i in range(len(subtypes))]
        acc_vals = [lin_acc[lin_idx]] + [subtype_recall_per_class[off + i] for i in range(len(subtypes))]

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))

        b1 = ax.bar(x - bar_w / 2, f1_vals, bar_w, label="F1", color=col_f1, alpha=0.85)
        b2 = ax.bar(x + bar_w / 2, acc_vals, bar_w, label="Accuracy (Recall)", color=col_acc, alpha=0.85)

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
            f"{lin_name}   |   Lineage F1: {lin_f1[lin_idx]:.3f}   Lineage Accuracy: {lin_acc[lin_idx]:.3f}",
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


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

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

    inferred_model = _infer_model_from_state_dict(state_dict)
    inferred_head = _infer_head_from_state_dict(state_dict)

    resolved_model = inferred_model if args.model == "auto" else args.model
    resolved_head = inferred_head if args.head == "auto" else args.head

    if resolved_model != inferred_model:
        print(
            f"Warning: requested --model {args.model} conflicts with checkpoint ({inferred_model}); using inferred model {inferred_model}.",
            flush=True,
        )
        resolved_model = inferred_model
    if resolved_head != inferred_head:
        print(
            f"Warning: requested --head {args.head} conflicts with checkpoint ({inferred_head}); using inferred head {inferred_head}.",
            flush=True,
        )
        resolved_head = inferred_head

    print(
        f"Starting evaluation: model={resolved_model}, head={resolved_head}, "
        f"weights={args.weights}, batch_size={args.batch_size}, cam_count={args.cam_count}, split_mode={args.split_mode}",
        flush=True,
    )

    # End-to-end evaluation
    print("Building validation loader...", flush=True)
    _, val_loader, lineages, subtype_counts, _ = build_loaders(
        batch_size=args.batch_size,
        include_hybrid=args.hybrid,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
    )
    val_dataset = val_loader.dataset

    if args.max_val_samples is not None and args.max_val_samples > 0 and args.max_val_samples < len(val_dataset.samples):
        rng = np.random.default_rng(42)
        selected = np.sort(rng.choice(len(val_dataset.samples), size=args.max_val_samples, replace=False))
        val_dataset.samples = [val_dataset.samples[i] for i in selected]
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=False,
        )
        print(f"Using validation subset: {len(val_dataset.samples)} samples", flush=True)

    print(f"Validation batches: {len(val_loader)} | classes(lineage): {len(lineages)}", flush=True)

    model = create_model(
        resolved_model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(resolved_head == "mlp"),
    )
    model = model.to(config.DEVICE)
    print(f"Loading weights from {weights_path}...", flush=True)
    _load_eval_weights(model, state_dict, weights_path)
    model.eval()
    print(f"Model ready on device: {config.DEVICE}", flush=True)

    lineage_targets = []
    subtype_targets = []
    lineage_logits = []
    subtype_logits_per_sample = []
    images_for_cam = []
    sample_paths = []

    with torch.no_grad():
        for batch_idx, (images, lineage_label_batch, subtype_label_batch) in enumerate(val_loader, 1):
            images = images.to(config.DEVICE)
            outputs = model(images)
            lineage_logits.append(outputs["lineage"].cpu())
            lineage_targets.append(lineage_label_batch.cpu())
            subtype_targets.append(subtype_label_batch.cpu())
            start_idx = (batch_idx - 1) * args.batch_size
            sample_paths.extend([path for path, _, _ in val_dataset.samples[start_idx : start_idx + images.size(0)]])

            per_sample = []
            for i in range(images.size(0)):
                row = {
                    head: outputs["subtype_logits"][head][i].cpu().numpy()
                    for head in outputs["subtype_logits"].keys()
                }
                per_sample.append(row)
            subtype_logits_per_sample.extend(per_sample)

            if len(images_for_cam) < args.cam_count:
                images_for_cam.extend(images[: max(0, args.cam_count - len(images_for_cam))].cpu())

            if batch_idx % 10 == 0 or batch_idx == len(val_loader):
                elapsed = time.time() - start_time
                print(
                    f"eval batch {batch_idx}/{len(val_loader)} | "
                    f"samples={batch_idx * args.batch_size} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    lineage_logits = torch.cat(lineage_logits, dim=0)
    lineage_targets = torch.cat(lineage_targets, dim=0).numpy()
    subtype_targets = torch.cat(subtype_targets, dim=0).numpy()

    lineage_metrics = compute_lineage_metrics(lineage_logits.numpy(), lineage_targets)
    subtype_metrics = compute_subtype_metrics(
        subtype_logits_per_sample,
        lineage_logits.numpy(),
        lineage_targets,
        subtype_targets,
    )
    hierarchical = hierarchical_accuracy_result(lineage_logits.numpy(), lineage_targets, subtype_logits_per_sample, subtype_targets)

    print("\nEvaluation Results")
    print("------------------")
    print(f"Lineage macro F1: {lineage_metrics['macro_f1']:.4f}")
    print(f"Lineage balanced accuracy: {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"Lineage top-2 accuracy: {top_k_accuracy(lineage_logits.numpy(), lineage_targets, k=2):.4f}")
    print(f"Subtyped hierarchical accuracy: {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"Hierarchical subset accuracy: lineage={hierarchical['lineage_acc']:.4f}, subtype={hierarchical['subtype_acc']:.4f}")
    print(f"ECE: {expected_calibration_error(lineage_logits.numpy(), lineage_targets):.4f}")

    # Lineage confusion matrix
    fig = plot_confusion_matrix(lineage_targets, lineage_metrics["predictions"], lineages, title="Lineage confusion matrix")
    fig.savefig(output_dir / "confusion_lineage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved confusion_lineage.png", flush=True)

    # Per-lineage subtype confusion matrices
    # subtype_targets are LOCAL (0-based per lineage), so filter by lineage_targets
    for lin_idx, lin_name in enumerate(config.LINEAGES):
        lin_subtypes = config.SUBTYPE_MAP.get(lin_name, [])
        n_sub = len(lin_subtypes)
        if n_sub == 0:
            continue
        mask = lineage_targets == lin_idx
        if mask.sum() == 0:
            continue
        tgt_local = subtype_targets[mask]
        prd_local = []
        sample_indices = np.where(mask)[0]
        for sample_idx in sample_indices:
            head_name = f"lineage_{lin_idx}"
            local_pred = int(np.argmax(subtype_logits_per_sample[sample_idx][head_name]))
            prd_local.append(local_pred)
        prd_local = np.array(prd_local)
        local_labels = list(range(n_sub))
        cm = sk_confusion_matrix(tgt_local, prd_local, labels=local_labels)
        fig_sub_cm, ax_sub_cm = plt.subplots(figsize=(max(5, n_sub * 1.4), max(4, n_sub * 1.2)))
        im_sub = ax_sub_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig_sub_cm.colorbar(im_sub, ax=ax_sub_cm)
        ax_sub_cm.set(
            xticks=np.arange(n_sub),
            yticks=np.arange(n_sub),
            xticklabels=lin_subtypes,
            yticklabels=lin_subtypes,
            ylabel="True label",
            xlabel="Predicted label",
            title=f"{lin_name} Subtype Confusion Matrix",
        )
        plt.setp(ax_sub_cm.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh_sub = cm.max() / 2.0 if cm.max() > 0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_sub_cm.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                               color="white" if cm[i, j] > thresh_sub else "black")
        plt.tight_layout()
        fname_sub_cm = output_dir / f"confusion_subtype_{lin_name.lower()}.png"
        fig_sub_cm.savefig(fname_sub_cm, dpi=150, bbox_inches="tight")
        plt.close(fig_sub_cm)
        print(f"Saved confusion_subtype_{lin_name.lower()}.png", flush=True)

    # Reliability diagram
    reliability_fig = plot_reliability_diagram(lineage_logits.numpy(), lineage_targets)
    reliability_fig.savefig(output_dir / "reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(reliability_fig)
    print("Saved reliability_diagram.png", flush=True)

    # --- Metrics summary bar chart ---
    summary_metrics = {
        "Lineage\nMacro F1": lineage_metrics["macro_f1"],
        "Lineage\nBalanced Acc": lineage_metrics["balanced_accuracy"],
        "Lineage\nTop-2 Acc": lineage_metrics["top2_accuracy"],
        "Subtype\nMacro F1": subtype_metrics["macro_f1"],
        "Hierarchical\nAccuracy": hierarchical["hierarchical_accuracy"],
        "Lineage\nAcc": hierarchical["lineage_acc"],
        "Subtype\nAcc": hierarchical["subtype_acc"],
        "ECE": expected_calibration_error(lineage_logits.numpy(), lineage_targets),
    }
    colors = ["#2196F3"] * 3 + ["#FF9800"] + ["#4CAF50"] * 3 + ["#E53935"]
    fig_sum, ax_sum = plt.subplots(figsize=(12, 5))
    bars = ax_sum.bar(list(summary_metrics.keys()), list(summary_metrics.values()),
                      color=colors, alpha=0.85, width=0.6, edgecolor="white")
    for bar, val in zip(bars, summary_metrics.values()):
        ax_sum.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_sum.set_ylim(0, 1.2)
    ax_sum.set_ylabel("Score")
    ax_sum.set_title(f"Evaluation Metrics Summary - {resolved_model.upper()}")
    ax_sum.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax_sum.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig_sum.savefig(output_dir / "metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig_sum)
    print("Saved metrics_summary.png", flush=True)

    # --- Per-lineage breakdown: one figure per lineage ---
    saved_breakdowns = _plot_lineage_subtype_breakdown(
        lineage_targets,
        lineage_metrics["predictions"],
        subtype_metrics["f1_per_class"],
        subtype_metrics["recall_per_class"],
        config.LINEAGES,
        output_dir,
    )
    for fname in saved_breakdowns:
        print(f"Saved {fname}", flush=True)

    # --- Subtype per-class bar chart ---
    n_cls = len(subtype_metrics["f1_per_class"])
    # Try to get real subtype names; fall back to indices
    all_subtypes_flat = [s for lin in config.LINEAGES for s in config.SUBTYPE_MAP[lin]]
    cls_names = all_subtypes_flat[:n_cls] if n_cls <= len(all_subtypes_flat) else [f"Class {i}" for i in range(n_cls)]
    x = np.arange(n_cls)
    w = 0.25
    fig_sub, ax_sub = plt.subplots(figsize=(max(9, n_cls * 1.4), 5))
    ax_sub.bar(x - w, subtype_metrics["precision_per_class"], w, label="Precision", color="#42A5F5", alpha=0.85)
    ax_sub.bar(x,      subtype_metrics["recall_per_class"],    w, label="Recall",    color="#66BB6A", alpha=0.85)
    ax_sub.bar(x + w,  subtype_metrics["f1_per_class"],        w, label="F1",        color="#FFA726", alpha=0.85)
    ax_sub.set_xticks(x)
    ax_sub.set_xticklabels(cls_names, rotation=30, ha="right", fontsize=9)
    ax_sub.set_ylim(0, 1.2)
    ax_sub.set_ylabel("Score")
    ax_sub.set_title("Subtype Per-Class Metrics (Precision / Recall / F1)")
    ax_sub.legend()
    ax_sub.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(subtype_metrics["support_per_class"]):
        ax_sub.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                    transform=ax_sub.get_xaxis_transform())
    plt.tight_layout()
    fig_sub.savefig(output_dir / "subtype_per_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig_sub)
    print("Saved subtype_per_class.png", flush=True)

    # --- Score-CAM ---
    print(f"Generating Score-CAM ({len(images_for_cam)} images collected)...", flush=True)
    if len(images_for_cam) == 0:
        print("  WARNING: no images collected for CAM, skipping.", flush=True)
    else:
        try:
            target_layer = select_target_layer(model, resolved_model)
            scorecam = ScoreCAM(model, target_layer)
            saved_cam = 0
            for idx in range(min(args.cam_count, len(images_for_cam))):
                try:
                    cam_map, target_class = scorecam(images_for_cam[idx].unsqueeze(0).to(config.DEVICE))
                    raw_path = sample_paths[idx]
                    overlay = overlay_cam_on_image(raw_path, cam_map)
                    # Side-by-side: original | CAM overlay
                    orig = Image.open(raw_path).convert("RGB").resize(
                        (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.BILINEAR
                    )
                    combined = Image.new("RGB", (orig.width * 2 + 10, orig.height), (255, 255, 255))
                    combined.paste(orig, (0, 0))
                    combined.paste(overlay, (orig.width + 10, 0))
                    fname = cam_dir / f"scorecam_{resolved_model}_{idx+1}_{lineages[target_class]}.png"
                    combined.save(fname)
                    saved_cam += 1
                    print(f"  CAM {idx+1}/{min(args.cam_count, len(images_for_cam))} saved", flush=True)
                except Exception as cam_err:
                    print(f"  CAM {idx+1} failed: {cam_err}", flush=True)
            scorecam.release()
            print(f"Score-CAM done: {saved_cam} images saved to {cam_dir}", flush=True)
        except Exception as setup_err:
            print(f"  ScoreCAM setup failed: {setup_err}", flush=True)

    summary_path = output_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("Lineage metrics:\n")
        for key, value in lineage_metrics.items():
            if key != "confusion_matrix" and key != "predictions":
                fp.write(f"{key}: {value}\n")
        fp.write("\nSubtype metrics:\n")
        for key, value in subtype_metrics.items():
            fp.write(f"{key}: {value}\n")
        fp.write("\nHierarchical metrics:\n")
        for key, value in hierarchical.items():
            fp.write(f"{key}: {value}\n")

    total_elapsed = time.time() - start_time
    print(f"Saved results to {output_dir}")
    print(f"Saved CAM images to {cam_dir}")
    print(f"Evaluation finished in {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()

