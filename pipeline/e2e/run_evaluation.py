import argparse
import re
import sys
import time
from pathlib import Path

# Make `pipeline` importable as a top-level package whether the script is run
# directly (`python pipeline/baseline/run_evaluation.py`) or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix as sk_confusion_matrix, f1_score, recall_score,
)
from torch.utils.data import DataLoader  # noqa: E402

from pipeline.lib import config  # noqa: E402
from pipeline.lib.data_utils import build_loaders  # noqa: E402
from pipeline.lib.evaluation.gradcam import ScoreCAM, select_target_layer  # noqa: E402
from pipeline.lib.evaluation.metrics import (  # noqa: E402
    compute_lineage_metrics,
    compute_subtype_metrics,
    expected_calibration_error,
    hierarchical_accuracy_result,
    top_k_accuracy,
)
from pipeline.lib.evaluation.visualization import (  # noqa: E402
    overlay_cam_on_image,
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from pipeline.e2e.models import create_model  # noqa: E402


# ------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate hierarchical cell classifiers.")
    parser.add_argument("--model", choices=["auto", "vit", "mobilenet", "resnet", "foundation"], default="auto", help="Backbone model to evaluate. Use 'auto' to infer from checkpoint. Pass 'foundation' explicitly together with --foundation-name and --foundation-checkpoint.")
    parser.add_argument("--foundation-name", choices=["uni", "phikon"], default=None,
                        help="Required when --model foundation. Which pathology SSL encoder was used.")
    parser.add_argument("--foundation-checkpoint", type=str, default=None,
                        help="Required when --model foundation. Path to encoder weights (file for UNI, directory for Phikon).")
    parser.add_argument("--head", choices=["auto", "linear", "mlp"], default="auto", help="Subtype head architecture used when training the checkpoint.")
    parser.add_argument("--weights", type=str, required=True, help="Path to saved model weights.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for validation.")
    parser.add_argument("--split-mode", choices=["spatial", "random"], default="spatial", help="Split mode, should match training setup.")
    parser.add_argument("--split", choices=["val", "test"], default="test",
                        help="Which held-out partition to evaluate on. 'test' is the unbiased final report; 'val' replicates training-time monitoring.")
    parser.add_argument("--spatial-tile-size", type=int, default=1024, help="Tile size used for spatial grouping when split mode is spatial.")
    parser.add_argument("--metadata-dir", type=str, default=None, help="Path to metadata folder containing cbr.csv (defaults to Data/metadata_code).")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save evaluation results.")
    parser.add_argument("--cam-count", type=int, default=6, help="Number of Grad-CAM samples to save.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on evaluation sample count for faster evaluation (applies to whichever split was selected).")
    parser.add_argument("--hybrid", action="store_true", help="Evaluate including hybrid classes.")
    parser.add_argument("--use-spatial-features", action="store_true",
                        help="Enable spatial neighbor features (must match training-time setting). "
                             "Auto-detected from checkpoint state_dict if --use-spatial-features is omitted.")
    parser.add_argument("--use-shape-features", action="store_true",
                        help="Enable per-cell morphology features (must match training-time setting). "
                             "Auto-detected jointly with --use-spatial-features by inspecting the trained "
                             "spatial_encoder's input dimension.")
    parser.add_argument("--aux-fusion-threshold", type=float, default=0.0,
                        help="If >0 and the checkpoint has an aux Immune-vs-Stromal head, fuse predictions: "
                             "when |P(Immune)-P(Stromal)| < threshold, defer to aux head. Default 0 = main head only.")
    parser.add_argument("--aux-tumour-stromal-fusion-threshold", type=float, default=0.0,
                        help="Plan H. If >0 and the checkpoint has an aux Tumour-vs-Stromal head, fuse: "
                             "when |P(Tumour)-P(Stromal)| < threshold, defer to that aux head. Default 0 = no fusion.")
    parser.add_argument("--routing", choices=["hard", "soft"], default="hard",
                        help="Subtype routing mode. 'hard' matches legacy argmax lineage routing. "
                             "'soft' scores all subtype heads as P(lineage)*P(subtype|lineage).")
    parser.add_argument("--flat-blend-weight", type=float, default=0.0,
                        help="When --routing soft and checkpoint has a trained flat_head, blend flat-head "
                             "13-class probabilities into hierarchical probabilities. 0 disables blend; "
                             "try 0.2-0.5 for flat-aux checkpoints.")
    return parser.parse_args()


# ------------------------------------------------------------
# Checkpoint Loading & Inference
# ------------------------------------------------------------

def _checkpoint_uses_spatial_features(state_dict) -> bool:
    """Detect from state_dict whether training used spatial features."""
    if not isinstance(state_dict, dict):
        return False
    return any(k.startswith("spatial_encoder.") for k in state_dict)


def _detect_spatial_dim_from_checkpoint(state_dict):
    """Read the spatial_encoder's first Linear input dim to recover total spatial_dim.

    Returns None if the checkpoint has no spatial encoder.
    """
    if not isinstance(state_dict, dict):
        return None
    for k, v in state_dict.items():
        if k.startswith("spatial_encoder.") and k.endswith(".weight") and v.ndim == 2:
            # The first Linear of the encoder maps spatial_dim → 32
            return int(v.shape[1])
    return None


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
    # Phikon (HuggingFace AutoModel wrapped via _PhikonWrap.self.hf)
    if any(k.startswith("backbone.hf.") for k in keys):
        return "foundation"
    # UNI / other timm-based foundation backbones — they use cls_token (no underscore variant differs)
    if any(k.startswith("backbone.cls_token") or k.startswith("backbone.patch_embed.") for k in keys):
        return "foundation"
    # torchvision vit_b_16
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder") for k in keys):
        return "vit"
    if any(k.startswith("backbone.features.") for k in keys):
        return "mobilenet"
    return "resnet"


def _infer_foundation_name_from_state_dict(state_dict):
    """Heuristic: foundation/Phikon has 'backbone.hf.' prefix; UNI uses raw timm keys."""
    if not isinstance(state_dict, dict):
        return None
    keys = state_dict.keys()
    if any(k.startswith("backbone.hf.") for k in keys):
        return "phikon"
    if any(k.startswith("backbone.cls_token") or k.startswith("backbone.patch_embed.") for k in keys):
        return "uni"
    return None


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

    # Architecture additions (Step 3 / Step 2) are not present in older checkpoints.
    # These keys can be safely re-initialised — the model still works, but features
    # using these heads (aux fusion, spatial features) will be no-ops or use random init.
    BACKWARD_COMPAT_OPTIONAL_PREFIXES = (
        "aux_immune_stromal_head.",   # added in Step 3
        "aux_tumour_stromal_head.",   # added in Plan H (Section 55)
        "flat_head.",                 # optional flat 13-class auxiliary head
        "spatial_encoder.",           # added in Step 2
    )

    try:
        model.load_state_dict(state_dict, strict=True)
        return
    except RuntimeError:
        pass  # Try the lenient path below.

    # Lenient retry: only allow the well-known optional architecture additions to be missing.
    # Any unexpected missing/extra key still raises.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in missing if not k.startswith(BACKWARD_COMPAT_OPTIONAL_PREFIXES)]
    if bad_missing or unexpected:
        msg = (
            f"Failed to load weights from {weights_path}.\n"
            f"  unexpected keys: {unexpected}\n"
            f"  unexpected-missing keys: {bad_missing}\n"
            "If model head differs, set --head mlp/linear to match training. "
            "If this checkpoint was trained with an older model implementation, retrain or export a compatible state_dict."
        )
        raise RuntimeError(msg)
    # Only optional architecture additions are missing — accept with a warning.
    print(
        f"NOTE: checkpoint does not contain optional newer architecture parts {missing}. "
        f"They were initialised randomly; aux fusion / spatial features will be no-ops "
        f"or untrained. This is normal when re-evaluating older checkpoints.",
        flush=True,
    )


# ------------------------------------------------------------
# Plotting Helpers
# ------------------------------------------------------------

def _compute_subtype_lineage_breakdown(
    lineage_targets, lineage_preds,
    subtype_targets, lineages,
):
    """For each (gt_lineage, gt_subtype), compute predicted lineage distribution.

    Returns: dict mapping (lin_idx, sub_idx) → {
        "name": str (e.g. 'Macrophages_2'),
        "support": int,
        "lineage_recall": float,           # fraction predicted as correct lineage
        "predicted_dist": list[float],     # P(predicted_lineage | gt_subtype)
    }
    """
    breakdown = {}
    for lin_idx, lin_name in enumerate(lineages):
        if lin_name not in config.SUBTYPE_MAP:
            continue
        subtypes = config.SUBTYPE_MAP[lin_name]
        for sub_idx, sub_name in enumerate(subtypes):
            mask = (lineage_targets == lin_idx) & (subtype_targets == sub_idx)
            n = int(mask.sum())
            if n == 0:
                continue
            preds = lineage_preds[mask]
            dist = [float((preds == k).sum()) / n for k in range(len(lineages))]
            breakdown[(lin_idx, sub_idx)] = {
                "name": sub_name,
                "support": n,
                "lineage_recall": dist[lin_idx],
                "predicted_dist": dist,
            }
    return breakdown


def _plot_subtype_lineage_breakdown(breakdown, lineages, output_dir):
    """One stacked-bar figure per lineage: x-axis = subtypes within lineage, bars stacked by predicted lineage."""
    saved = []
    palette = ["#E53935", "#1E88E5", "#43A047"]  # Tumour, Immune, Stromal
    for lin_idx, lin_name in enumerate(lineages):
        rows = [(k, v) for k, v in breakdown.items() if k[0] == lin_idx]
        if not rows:
            continue
        rows.sort(key=lambda kv: kv[0][1])
        names = [v["name"] for _, v in rows]
        supports = [v["support"] for _, v in rows]
        dist = np.array([v["predicted_dist"] for _, v in rows])  # (n_sub, n_lineage)

        fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.1), 5))
        x = np.arange(len(names))
        bottom = np.zeros(len(names))
        for k in range(len(lineages)):
            color = palette[k] if k < len(palette) else "#888888"
            label = f"Predicted {lineages[k]}"
            ax.bar(x, dist[:, k], bottom=bottom, color=color, alpha=0.85, label=label, edgecolor="white")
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
        fname = f"lineage_breakdown_{lin_name.lower()}.png"
        fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname)
    return saved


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
    inferred_foundation_name = _infer_foundation_name_from_state_dict(state_dict)

    # Detect what spatial/shape features the checkpoint was trained with.
    # The spatial_encoder's input dim is the SUM of (5 if spatial) + (7 if shape).
    ckpt_spatial_dim = _detect_spatial_dim_from_checkpoint(state_dict)
    if ckpt_spatial_dim is None:
        # No spatial encoder in checkpoint → CLI flags decide (but lookup will be zero
        # since spatial_dim_for_model below ends up = 0 unless user forces it).
        use_spatial = args.use_spatial_features
        use_shape = args.use_shape_features
    else:
        # Reverse-engineer the combination from the encoder's input dim.
        # 5 = spatial only ; 7 = shape only ; 12 = both.
        if ckpt_spatial_dim == 5:
            use_spatial, use_shape = True, False
        elif ckpt_spatial_dim == 7:
            use_spatial, use_shape = False, True
        elif ckpt_spatial_dim == 12:
            use_spatial, use_shape = True, True
        else:
            print(f"WARNING: spatial_encoder input dim={ckpt_spatial_dim} doesn't match a known "
                  f"(spatial=5, shape=7, both=12) combination. Falling back to CLI flags.", flush=True)
            use_spatial = args.use_spatial_features
            use_shape = args.use_shape_features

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

    # Resolve foundation-specific args (only relevant when resolved_model == "foundation").
    resolved_foundation_name = args.foundation_name or inferred_foundation_name
    resolved_foundation_checkpoint = args.foundation_checkpoint
    if resolved_model == "foundation":
        if resolved_foundation_name is None:
            raise ValueError(
                "Could not infer foundation backbone from checkpoint. "
                "Pass --foundation-name {uni|phikon} explicitly."
            )
        if resolved_foundation_checkpoint is None:
            raise ValueError(
                "--foundation-checkpoint is required when --model foundation. "
                "Use the same path you used for training (e.g. ./pretrained/phikon for Phikon, "
                "./pretrained/uni/pytorch_model.bin for UNI)."
            )

    print(
        f"Starting evaluation: model={resolved_model}, head={resolved_head}, "
        f"foundation={resolved_foundation_name if resolved_model == 'foundation' else 'n/a'}, "
        f"weights={args.weights}, batch_size={args.batch_size}, cam_count={args.cam_count}, split_mode={args.split_mode}",
        flush=True,
    )

    # End-to-end evaluation
    print(f"Spatial neighbor features: {'ENABLED' if use_spatial else 'disabled'} | "
          f"Shape features: {'ENABLED' if use_shape else 'disabled'}", flush=True)
    print(f"Building loaders (evaluating on '{args.split}' split)...", flush=True)
    _, val_loader, test_loader, lineages, subtype_counts, _ = build_loaders(
        batch_size=args.batch_size,
        include_hybrid=args.hybrid,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
        use_spatial_features=use_spatial,
        use_shape_features=use_shape,
    )
    eval_loader = test_loader if args.split == "test" else val_loader
    eval_dataset = eval_loader.dataset

    if args.max_val_samples is not None and args.max_val_samples > 0 and args.max_val_samples < len(eval_dataset.samples):
        rng = np.random.default_rng(42)
        selected = np.sort(rng.choice(len(eval_dataset.samples), size=args.max_val_samples, replace=False))
        eval_dataset.samples = [eval_dataset.samples[i] for i in selected]
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=False,
        )
        print(f"Using {args.split} subset: {len(eval_dataset.samples)} samples", flush=True)

    # Re-bind val_loader / val_dataset names so the rest of the file (CAM extraction,
    # confusion plotting, etc.) keeps working without a mass rename.
    val_loader = eval_loader
    val_dataset = eval_dataset
    print(f"Eval batches ({args.split}): {len(val_loader)} | classes(lineage): {len(lineages)}", flush=True)

    from pipeline.lib.spatial_features import SPATIAL_FEATURE_DIM, SHAPE_FEATURE_DIM
    spatial_dim_for_model = (
        (SPATIAL_FEATURE_DIM if use_spatial else 0)
        + (SHAPE_FEATURE_DIM if use_shape else 0)
    )
    model = create_model(
        resolved_model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(resolved_head == "mlp"),
        spatial_dim=spatial_dim_for_model,
        foundation_name=resolved_foundation_name if resolved_model == "foundation" else None,
        foundation_checkpoint=resolved_foundation_checkpoint if resolved_model == "foundation" else None,
        foundation_freeze=True,  # eval always uses frozen backbone (matches typical training)
    )
    model = model.to(config.DEVICE)
    print(f"Loading weights from {weights_path}...", flush=True)
    checkpoint_has_flat_head = any(k.startswith("flat_head.") for k in state_dict)
    _load_eval_weights(model, state_dict, weights_path)
    flat_blend_weight = args.flat_blend_weight
    if flat_blend_weight > 0.0 and not checkpoint_has_flat_head:
        print("WARNING: --flat-blend-weight requested but checkpoint has no trained flat_head; disabling flat blend.", flush=True)
        flat_blend_weight = 0.0
    model.eval()
    print(f"Model ready on device: {config.DEVICE}", flush=True)

    lineage_targets = []
    subtype_targets = []
    lineage_logits = []
    subtype_logits_per_sample = []
    images_for_cam = []
    sample_paths = []

    aux_logits_all = []
    aux_ts_logits_all = []
    flat_logits_all = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader, 1):
            images, spatial, lineage_label_batch, subtype_label_batch = batch
            images = images.to(config.DEVICE)
            spatial = spatial.to(config.DEVICE)
            outputs = model(images, spatial=spatial)
            lineage_logits.append(outputs["lineage"].cpu())
            if "flat_logits" in outputs:
                flat_logits_all.append(outputs["flat_logits"].cpu())
            if "aux_immune_stromal" in outputs:
                aux_logits_all.append(outputs["aux_immune_stromal"].cpu())
            if "aux_tumour_stromal" in outputs:
                aux_ts_logits_all.append(outputs["aux_tumour_stromal"].cpu())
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
    flat_logits = torch.cat(flat_logits_all, dim=0).numpy() if flat_logits_all else None
    lineage_targets = torch.cat(lineage_targets, dim=0).numpy()
    subtype_targets = torch.cat(subtype_targets, dim=0).numpy()

    # Apply auxiliary Immune-vs-Stromal fusion if requested AND model has the aux head.
    if args.aux_fusion_threshold > 0.0 and len(aux_logits_all) > 0:
        aux_logits_cat = torch.cat(aux_logits_all, dim=0).numpy()
        main_probs = torch.softmax(lineage_logits, dim=1).numpy()
        immune_idx = config.LINEAGES.index("Immune")
        stromal_idx = config.LINEAGES.index("Stromal")
        main_preds = lineage_logits.numpy().argmax(axis=1)
        is_imm_or_str = (main_preds == immune_idx) | (main_preds == stromal_idx)
        uncertain = is_imm_or_str & (np.abs(main_probs[:, immune_idx] - main_probs[:, stromal_idx]) < args.aux_fusion_threshold)
        n_fused = int(uncertain.sum())
        print(f"Aux fusion (Imm-Str): replacing {n_fused}/{len(main_preds)} uncertain Immune/Stromal predictions "
              f"(threshold={args.aux_fusion_threshold}).", flush=True)
        if n_fused > 0:
            aux_pred = aux_logits_cat.argmax(axis=1)  # 0=Immune, 1=Stromal
            new_lineage = np.where(aux_pred == 0, immune_idx, stromal_idx).astype(np.int64)
            # Build a fused lineage logits: keep original logits but force the predicted class
            # to match the fused decision by setting that class's logit to a high value.
            fused = lineage_logits.numpy().copy()
            for i in np.where(uncertain)[0]:
                fused[i] = lineage_logits.numpy()[i].copy()
                fused[i, new_lineage[i]] = fused[i].max() + 5.0  # ensure argmax flips
            lineage_logits = torch.from_numpy(fused)

    # Plan H: Apply auxiliary Tumour-vs-Stromal fusion if requested AND model has it.
    if args.aux_tumour_stromal_fusion_threshold > 0.0 and len(aux_ts_logits_all) > 0:
        aux_ts_cat = torch.cat(aux_ts_logits_all, dim=0).numpy()
        main_probs = torch.softmax(lineage_logits, dim=1).numpy()
        tumour_idx = config.LINEAGES.index("Tumour")
        stromal_idx = config.LINEAGES.index("Stromal")
        main_preds = lineage_logits.numpy().argmax(axis=1)
        is_tum_or_str = (main_preds == tumour_idx) | (main_preds == stromal_idx)
        uncertain = is_tum_or_str & (np.abs(main_probs[:, tumour_idx] - main_probs[:, stromal_idx]) < args.aux_tumour_stromal_fusion_threshold)
        n_fused = int(uncertain.sum())
        print(f"Aux fusion (Tum-Str): replacing {n_fused}/{len(main_preds)} uncertain Tumour/Stromal predictions "
              f"(threshold={args.aux_tumour_stromal_fusion_threshold}).", flush=True)
        if n_fused > 0:
            aux_pred = aux_ts_cat.argmax(axis=1)  # 0=Tumour, 1=Stromal
            new_lineage = np.where(aux_pred == 0, tumour_idx, stromal_idx).astype(np.int64)
            fused = lineage_logits.numpy().copy()
            for i in np.where(uncertain)[0]:
                fused[i] = lineage_logits.numpy()[i].copy()
                fused[i, new_lineage[i]] = fused[i].max() + 5.0
            lineage_logits = torch.from_numpy(fused)

    lineage_metrics = compute_lineage_metrics(lineage_logits.numpy(), lineage_targets)
    subtype_metrics = compute_subtype_metrics(
        subtype_logits_per_sample,
        lineage_logits.numpy(),
        lineage_targets,
        subtype_targets,
        routing=args.routing,
        flat_logits=flat_logits,
        flat_blend_weight=flat_blend_weight,
    )
    hierarchical = hierarchical_accuracy_result(
        lineage_logits.numpy(),
        lineage_targets,
        subtype_logits_per_sample,
        subtype_targets,
        routing=args.routing,
        flat_logits=flat_logits,
        flat_blend_weight=flat_blend_weight,
    )

    print("\nEvaluation Results")
    print("------------------")
    print(f"Lineage macro F1: {lineage_metrics['macro_f1']:.4f}")
    print(f"Lineage balanced accuracy: {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"Lineage top-2 accuracy: {top_k_accuracy(lineage_logits.numpy(), lineage_targets, k=2):.4f}")
    print(f"Subtyped hierarchical accuracy: {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"Hierarchical subset accuracy: lineage={hierarchical['lineage_acc']:.4f}, subtype={hierarchical['subtype_acc']:.4f}")
    print(f"Routing: {args.routing} | flat_blend_weight={flat_blend_weight:.2f}")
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

    # --- Lineage-level diagnosis: for each GT subtype, what fraction goes to each predicted lineage? ---
    # This directly tests "Mac2 is misclassified as Stromal at the lineage head" hypothesis.
    subtype_lineage_breakdown = _compute_subtype_lineage_breakdown(
        lineage_targets,
        lineage_metrics["predictions"],
        subtype_targets,
        config.LINEAGES,
    )
    saved_breakdown_pngs = _plot_subtype_lineage_breakdown(
        subtype_lineage_breakdown, config.LINEAGES, output_dir,
    )
    for fname in saved_breakdown_pngs:
        print(f"Saved {fname}", flush=True)

    print("\nLineage-level recall per subtype (target lineage fraction):")
    breakdown_lines = []
    for (lin_idx, _), info in sorted(subtype_lineage_breakdown.items()):
        lin_name = config.LINEAGES[lin_idx]
        dist_str = ", ".join(f"{config.LINEAGES[k]}={info['predicted_dist'][k]:.2f}"
                             for k in range(len(config.LINEAGES)))
        line = (f"  {lin_name}/{info['name']:<25s} (n={info['support']:>5d}) "
                f"-> recall={info['lineage_recall']:.3f}  [{dist_str}]")
        print(line)
        breakdown_lines.append(line)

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
        fp.write(f"\nRouting: {args.routing}\n")
        fp.write(f"flat_blend_weight: {flat_blend_weight}\n")
        fp.write("\nLineage-level recall per subtype:\n")
        for line in breakdown_lines:
            fp.write(line + "\n")

    total_elapsed = time.time() - start_time
    print(f"Saved results to {output_dir}")
    print(f"Saved CAM images to {cam_dir}")
    print(f"Evaluation finished in {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()

