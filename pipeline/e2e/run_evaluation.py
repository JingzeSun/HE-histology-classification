import argparse
import contextlib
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
    parser.add_argument("--model", choices=["auto", "vit", "mobilenet", "resnet", "foundation", "pixel"], default="auto", help="Backbone model to evaluate. Use 'auto' to infer from checkpoint. Pass 'foundation' explicitly together with --foundation-name and --foundation-checkpoint.")
    parser.add_argument("--pixel-pool-size", type=int, default=0,
                        help="Pixel model only. Must match the value used at training time. "
                             "Auto-detected from checkpoint flat_head.weight shape when --model auto.")
    parser.add_argument("--foundation-name", choices=["uni", "phikon", "virchow2"], default=None,
                        help="Required when --model foundation. Which pathology SSL encoder was used.")
    parser.add_argument("--foundation-checkpoint", type=str, default=None,
                        help="Required when --model foundation. Path to encoder weights (file for UNI, directory for Phikon).")
    parser.add_argument("--head", choices=["auto", "linear", "mlp"], default="auto", help="Subtype head architecture used when training the checkpoint.")
    parser.add_argument("--weights", type=str, required=True, help="Path to saved model weights.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for validation.")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE,
                        help="Input resolution (H=W). Must match the value used at training time. "
                             "Default 224; use 448 only for virchow2 checkpoints trained at 448 "
                             "(timm dynamic_img_size interp on the pos embeds at forward).")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS,
                        help="DataLoader workers. Pure I/O speed knob; checkpoints unaffected.")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="Autocast dtype for the inference forward pass. bf16 is ~2x faster "
                             "than fp32 on Ampere+ and gives nearly identical predictions. "
                             "Default fp32 matches historical eval numerics exactly.")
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
    parser.add_argument("--lineage-temperature", type=float, default=1.0,
                        help="Temperature applied to lineage logits before soft routing. "
                             ">1 softens overconfident lineage probabilities; ignored for hard routing.")
    parser.add_argument("--auto-lineage-temperature", action="store_true",
                        help="Step 2 (calibration). Fit lineage temperature on the val split via NLL "
                             "minimisation, then apply it to whichever --split is being evaluated. "
                             "Overrides --lineage-temperature when set.")
    # Step 7 — EMA + TTA
    parser.add_argument("--use-ema", action="store_true",
                        help="If checkpoint has 'ema_state', load that instead of 'model_state'.")
    parser.add_argument("--tta", choices=["none", "hflip", "rotflip"], default="none",
                        help="Test-time augmentation. 'hflip' = 2-view (identity + h-flip). "
                             "'rotflip' = 8-view dihedral (4 rotations x 2 flips). Logits averaged.")
    # Step 6 — soft aux fusion
    parser.add_argument("--aux-fusion-mode", choices=["hard", "soft"], default="hard",
                        help="'hard' = legacy threshold + logit override. 'soft' = sigmoid-weighted "
                             "blend of main and aux probs (no discrete switch).")
    parser.add_argument("--aux-fusion-sharpness", type=float, default=20.0,
                        help="Sharpness of the soft fusion sigmoid (only used when --aux-fusion-mode soft).")
    # Step 5 — spatial late fusion blend
    parser.add_argument("--spatial-blend-alpha", type=float, default=0.0,
                        help="If checkpoint has a trained spatial_late_head, blend its 13-class probs: "
                             "P = (1-alpha)*P_image + alpha*P_spatial. 0 disables. Sweep 0.05-0.2.")
    # Step 3 — K+1 OOD subtype class
    parser.add_argument("--subtype-ood-class", action="store_true",
                        help="If subtype heads were trained with the K+1 OOD scheme, drop the last "
                             "(OOD) softmax column and renormalize before routing. Auto-detected from "
                             "checkpoint head dims when omitted.")
    # Step 1 — LoRA on foundation backbone
    parser.add_argument("--lora-alpha", type=float, default=16.0,
                        help="LoRA scaling alpha (effective scale = alpha/rank). Number of LoRA blocks "
                             "and rank are auto-detected from the checkpoint; alpha must match training "
                             "(default 16.0 matches the train-time default).")
    parser.add_argument("--predictions-out", type=str, default=None,
                        help="If set, also dump per-cell (path, gt_flat, pred_flat) to this "
                             ".npz file. Used by scripts/agreement_from_npz.py for "
                             "cross-model agreement analysis.")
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
    # Pixel baseline: no learned backbone — `backbone.*` keys are absent entirely.
    # All other models have at least one `backbone.*` parameter.
    if not any(k.startswith("backbone.") for k in keys):
        return "pixel"
    # Phikon (HuggingFace AutoModel wrapped via _PhikonWrap.self.hf)
    if any(k.startswith("backbone.hf.") for k in keys):
        return "foundation"
    # Virchow2 wrapper exposes timm under `backbone.model.*`; check first so
    # UNI's flat `backbone.cls_token` matcher below doesn't claim it.
    if any(k.startswith("backbone.model.") for k in keys):
        return "foundation"
    # UNI / other timm-based foundation backbones — flat keys, no wrapper.
    if any(k.startswith("backbone.cls_token") or k.startswith("backbone.patch_embed.") for k in keys):
        return "foundation"
    # torchvision vit_b_16
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder") for k in keys):
        return "vit"
    if any(k.startswith("backbone.features.") for k in keys):
        return "mobilenet"
    return "resnet"


def _detect_pixel_pool_size_from_checkpoint(state_dict, spatial_dim_in_ckpt, image_size):
    """For a pixel checkpoint, recover pool_size from flat_head.weight column count.

    head_in = feature_dim + spatial_emb_dim
        spatial_emb_dim = 32 if spatial_encoder is present, else 0
        feature_dim = 3 * pool_hw * pool_hw
    If pool_hw == image_size, training used pool_size=0 (no pool). Returns 0 in that case.
    """
    if not isinstance(state_dict, dict) or "flat_head.weight" not in state_dict:
        return 0
    head_in = int(state_dict["flat_head.weight"].shape[1])
    spatial_emb_dim = 32 if spatial_dim_in_ckpt and spatial_dim_in_ckpt > 0 else 0
    feature_dim = head_in - spatial_emb_dim
    if feature_dim <= 0 or feature_dim % 3 != 0:
        return 0
    pool_hw_sq = feature_dim // 3
    pool_hw = int(pool_hw_sq ** 0.5)
    if pool_hw * pool_hw != pool_hw_sq:
        return 0
    return 0 if pool_hw == image_size else pool_hw


def _infer_foundation_name_from_state_dict(state_dict):
    """Heuristic key-prefix detection:
        - 'backbone.hf.'    -> Phikon (HF AutoModel wrapper)
        - 'backbone.model.' -> Virchow2 (_Virchow2Wrap exposes timm under `.model`)
        - flat 'backbone.cls_token' -> UNI (raw timm encoder)
    """
    if not isinstance(state_dict, dict):
        return None
    keys = state_dict.keys()
    if any(k.startswith("backbone.hf.") for k in keys):
        return "phikon"
    if any(k.startswith("backbone.model.") for k in keys):
        return "virchow2"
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


def _infer_arch_knobs_from_state_dict(state_dict):
    """Detect Step 3-9 knobs from the trained checkpoint so eval can rebuild the model
    with matching dims even when the user forgets to pass the same CLI flags.

    Returns a dict with keys: head_style, projection_depth, spatial_late_dim,
    lineage_adapter_dim. Values default to the legacy/off behaviour when not
    detected, so loading a v6 ckpt yields all-default knobs.
    """
    if not isinstance(state_dict, dict):
        return {"head_style": "linear", "projection_depth": 1, "spatial_late_dim": 0,
                "lineage_adapter_dim": 0}
    keys = state_dict.keys()

    # head_style: Linear lineage_head has 'lineage_head.weight'; MLP has 'lineage_head.0.weight'.
    if "lineage_head.weight" in keys:
        head_style = "linear"
    elif any(k.startswith("lineage_head.0.") for k in keys):
        head_style = "mlp"
    else:
        head_style = "linear"

    # projection_depth: depth=1 has projection.0 (LN), .1 (Linear), .2 (GELU).
    # depth=2 adds projection.3 (Linear), .4 (GELU). Detect via presence of '.3.weight'.
    projection_depth = 2 if "projection.3.weight" in keys else 1

    # spatial_late_head: presence of any 'spatial_late_head.' key → enable.
    # The actual dim is fixed (64) inside the head, so any non-zero signal turns it on.
    spatial_late_dim = 1 if any(k.startswith("spatial_late_head.") for k in keys) else 0

    # lineage_adapter: detect via 'lineage_adapters.lineage_0.0.weight' shape (rows = adapter_dim).
    lineage_adapter_dim = 0
    for k, v in state_dict.items():
        if re.match(r"^lineage_adapters\.lineage_\d+\.0\.weight$", k) and v.ndim == 2:
            lineage_adapter_dim = int(v.shape[0])
            break

    # subtype_ood_class: out_features of subtype_heads.lineage_0's last Linear.
    # Compare against len(SUBTYPE_MAP[LINEAGES[0]]). If shape[0] == K+1, OOD class is enabled.
    subtype_ood_class = False
    candidates = []
    for k, v in state_dict.items():
        if k.startswith("subtype_heads.lineage_0.") and k.endswith(".weight") and v.ndim == 2:
            m = re.search(r"\.(\d+)\.weight$", k)
            idx = int(m.group(1)) if m else -1
            candidates.append((idx, int(v.shape[0])))
    if candidates:
        # Highest sub-index = the OUTPUT linear (last layer of an MLP, or the only layer of a Linear).
        out_features = max(candidates, key=lambda c: c[0])[1]
        expected_k = len(config.SUBTYPE_MAP[config.LINEAGES[0]])
        if out_features == expected_k + 1:
            subtype_ood_class = True

    # LoRA: count distinct transformer-block indices that have a `.lora_A` parameter.
    # Phikon keys look like `backbone.hf.encoder.layer.<N>.attention.attention.query.lora_A`;
    # UNI keys look like `backbone.blocks.<N>.attn.qkv.lora_A`.
    lora_layer_indices = set()
    lora_rank = 0
    for k, v in state_dict.items():
        if k.endswith(".lora_A") and v.ndim == 2:
            m = re.search(r"\.(?:layer|blocks)\.(\d+)\.", k)
            if m:
                lora_layer_indices.add(int(m.group(1)))
                lora_rank = int(v.shape[0])
    lora_blocks = len(lora_layer_indices)

    return {
        "head_style": head_style,
        "projection_depth": projection_depth,
        "spatial_late_dim": spatial_late_dim,
        "lineage_adapter_dim": lineage_adapter_dim,
        "subtype_ood_class": subtype_ood_class,
        "lora_blocks": lora_blocks,
        "lora_rank": lora_rank,
    }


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
        "spatial_late_head.",         # Step 5 — spatial-only late-fusion head
        "lineage_adapters.",          # Step 9 — per-lineage residual adapter MLP
    )
    # Unexpected keys that are safe to drop. The Phikon skeleton path builds
    # ViTModel with add_pooling_layer=False, but older ckpts trained via
    # AutoModel.from_pretrained have pooler weights — unused at inference
    # (forward reads last_hidden_state[:, 0]).
    BACKWARD_COMPAT_IGNORABLE_UNEXPECTED_PREFIXES = (
        "backbone.hf.pooler.",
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
    bad_unexpected = [
        k for k in unexpected
        if not k.startswith(BACKWARD_COMPAT_IGNORABLE_UNEXPECTED_PREFIXES)
    ]
    if bad_missing or bad_unexpected:
        msg = (
            f"Failed to load weights from {weights_path}.\n"
            f"  unexpected keys: {bad_unexpected}\n"
            f"  unexpected-missing keys: {bad_missing}\n"
            "If model head differs, set --head mlp/linear to match training. "
            "If this checkpoint was trained with an older model implementation, retrain or export a compatible state_dict."
        )
        raise RuntimeError(msg)
    # Only optional architecture additions are missing / safely-ignorable extras present —
    # accept with a warning.
    if missing:
        print(
            f"NOTE: checkpoint does not contain optional newer architecture parts {missing}. "
            f"They were initialised randomly; aux fusion / spatial features will be no-ops "
            f"or untrained. This is normal when re-evaluating older checkpoints.",
            flush=True,
        )
    if unexpected:
        print(
            f"NOTE: dropping unused checkpoint keys {unexpected} "
            f"(harmless — these layers are not part of the inference forward pass).",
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
# Test-Time Augmentation (Step 7)
# ------------------------------------------------------------

def _tta_views(images, mode: str):
    """Yield (transformed_images, ) tuples for the given TTA mode.

    Spatial / shape features are NOT augmented — they describe cell context
    independent of image orientation, so they pass through unchanged.
    """
    if mode == "none":
        return [images]
    if mode == "hflip":
        return [images, torch.flip(images, dims=[3])]
    if mode == "rotflip":
        rot1 = torch.rot90(images, k=1, dims=(2, 3))
        return [
            images,
            torch.flip(images, dims=[3]),
            torch.flip(images, dims=[2]),
            torch.flip(images, dims=[2, 3]),
            rot1,
            torch.rot90(images, k=3, dims=(2, 3)),
            torch.flip(rot1, dims=[3]),
            torch.flip(rot1, dims=[2]),
        ]
    raise ValueError(f"Unknown TTA mode: {mode}")


def _np_softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _apply_aux_fusion(
    lineage_logits: torch.Tensor,
    aux_logits_cat: np.ndarray,
    threshold: float,
    class_a_idx: int,
    class_b_idx: int,
    mode: str,
    sharpness: float,
    label: str,
) -> torch.Tensor:
    """Fuse a binary aux head into the main lineage logits between class_a and class_b.

    mode='hard': legacy threshold + logit override. Samples on the (a,b) boundary
                 with margin < threshold have their argmax forced to follow aux.
    mode='soft': sigmoid-weighted blend over the (a,b) probability mass.
                 w = sigmoid((threshold - |P_a - P_b|) * sharpness).
                 P_a' = (1-w)*P_a + w*mass_ab*P_aux_a, similar for b. Other classes unchanged.
    """
    if threshold <= 0.0 or aux_logits_cat is None or len(aux_logits_cat) == 0:
        return lineage_logits

    main_probs = torch.softmax(lineage_logits, dim=1).numpy()
    main_preds = lineage_logits.numpy().argmax(axis=1)
    n_total = len(main_preds)

    if mode == "hard":
        is_pair = (main_preds == class_a_idx) | (main_preds == class_b_idx)
        margin = np.abs(main_probs[:, class_a_idx] - main_probs[:, class_b_idx])
        uncertain = is_pair & (margin < threshold)
        n_fused = int(uncertain.sum())
        print(f"Aux fusion ({label}, hard): replacing {n_fused}/{n_total} uncertain predictions "
              f"(threshold={threshold}).", flush=True)
        if n_fused == 0:
            return lineage_logits
        aux_pred = aux_logits_cat.argmax(axis=1)  # 0 = class_a, 1 = class_b
        new_lineage = np.where(aux_pred == 0, class_a_idx, class_b_idx).astype(np.int64)
        fused = lineage_logits.numpy().copy()
        for i in np.where(uncertain)[0]:
            fused[i, new_lineage[i]] = fused[i].max() + 5.0
        return torch.from_numpy(fused)

    if mode == "soft":
        aux_probs = _np_softmax(aux_logits_cat)
        margin = np.abs(main_probs[:, class_a_idx] - main_probs[:, class_b_idx])
        w = 1.0 / (1.0 + np.exp(-(threshold - margin) * sharpness))
        mass = main_probs[:, class_a_idx] + main_probs[:, class_b_idx]
        new_probs = main_probs.copy()
        new_probs[:, class_a_idx] = (1.0 - w) * main_probs[:, class_a_idx] + w * mass * aux_probs[:, 0]
        new_probs[:, class_b_idx] = (1.0 - w) * main_probs[:, class_b_idx] + w * mass * aux_probs[:, 1]
        new_probs = new_probs / new_probs.sum(axis=1, keepdims=True)
        new_logits = np.log(np.clip(new_probs, 1e-12, None))
        n_active = int((w > 0.05).sum())
        n_flip = int((new_logits.argmax(axis=1) != main_preds).sum())
        print(f"Aux fusion ({label}, soft): blend active on {n_active}/{n_total} samples "
              f"(w>0.05); argmax flipped on {n_flip}. threshold={threshold}, sharpness={sharpness}.",
              flush=True)
        return torch.from_numpy(new_logits)

    raise ValueError(f"Unknown aux_fusion_mode: {mode!r}")


def _forward_with_tta(model, images, spatial, mode: str):
    """Run model on TTA views and average logits (NOT softmax probs — keeps calibration)."""
    views = _tta_views(images, mode)
    if len(views) == 1:
        return model(views[0], spatial=spatial)

    accum = None
    for view in views:
        out = model(view, spatial=spatial)
        if accum is None:
            accum = {}
            for k, v in out.items():
                if isinstance(v, dict):
                    accum[k] = {sk: sv.clone() for sk, sv in v.items()}
                else:
                    accum[k] = v.clone()
        else:
            for k, v in out.items():
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        accum[k][sk] = accum[k][sk] + sv
                else:
                    accum[k] = accum[k] + v
    n = float(len(views))
    averaged = {}
    for k, v in accum.items():
        if isinstance(v, dict):
            averaged[k] = {sk: sv / n for sk, sv in v.items()}
        else:
            averaged[k] = v / n
    return averaged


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
    if args.use_ema and isinstance(payload, dict) and "ema_state" in payload:
        state_dict = payload["ema_state"]
        print("Loading EMA weights (--use-ema).", flush=True)
    else:
        state_dict = _extract_state_dict(payload)
        if args.use_ema:
            print("WARNING: --use-ema requested but checkpoint has no 'ema_state'; using model_state.", flush=True)

    inferred_model = _infer_model_from_state_dict(state_dict)
    inferred_head = _infer_head_from_state_dict(state_dict)
    inferred_foundation_name = _infer_foundation_name_from_state_dict(state_dict)
    arch_knobs = _infer_arch_knobs_from_state_dict(state_dict)
    nontrivial_knobs = {k: v for k, v in arch_knobs.items() if v not in (False, 0, "linear", 1)}
    if nontrivial_knobs:
        print(f"Detected non-default arch knobs from checkpoint: {nontrivial_knobs}", flush=True)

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
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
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
    # For pixel checkpoints, recover the training-time pool_size from the
    # flat_head shape so the user doesn't have to remember it.
    resolved_pixel_pool = args.pixel_pool_size
    if resolved_model == "pixel" and resolved_pixel_pool == 0:
        resolved_pixel_pool = _detect_pixel_pool_size_from_checkpoint(
            state_dict, spatial_dim_for_model, args.image_size,
        )
        if resolved_pixel_pool > 0:
            print(f"Detected pixel pool_size={resolved_pixel_pool} from checkpoint.", flush=True)

    model = create_model(
        resolved_model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(resolved_head == "mlp"),
        spatial_dim=spatial_dim_for_model,
        foundation_name=resolved_foundation_name if resolved_model == "foundation" else None,
        foundation_checkpoint=resolved_foundation_checkpoint if resolved_model == "foundation" else None,
        foundation_freeze=True,  # eval always uses frozen backbone (matches typical training)
        head_style=arch_knobs["head_style"],
        projection_depth=arch_knobs["projection_depth"],
        subtype_ood_class=arch_knobs["subtype_ood_class"],
        spatial_late_dim=arch_knobs["spatial_late_dim"],
        lineage_adapter_dim=arch_knobs["lineage_adapter_dim"],
        image_size=args.image_size,
        pixel_pool_size=resolved_pixel_pool,
    )
    # Step 1 — re-apply LoRA wrap if the checkpoint was trained with it. Detected by
    # the presence of `.lora_A` keys in state_dict; alpha is not stored in state_dict
    # so we use --lora-alpha (default 16, matching the training-side default).
    if arch_knobs["lora_blocks"] > 0:
        if resolved_model != "foundation":
            print(f"WARNING: checkpoint has LoRA params but resolved model is {resolved_model!r} "
                  f"(only 'foundation' supports LoRA). State_dict will fail to load.", flush=True)
        else:
            from pipeline.e2e.models.lora import apply_lora_to_foundation
            apply_lora_to_foundation(
                model,
                n_blocks=arch_knobs["lora_blocks"],
                rank=arch_knobs["lora_rank"],
                alpha=args.lora_alpha,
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

    # Step 2 — auto temperature: fit T on val split before main eval pass.
    # Calibration pass always uses TTA=none to keep the fitted T comparable across
    # eval-time TTA settings (TTA-averaged logits would have different effective scale).
    effective_temperature = float(args.lineage_temperature)
    if args.auto_lineage_temperature:
        from pipeline.e2e.calibration import fit_temperature
        if args.split == "val":
            print("WARNING: --auto-lineage-temperature with --split val fits T on the same split "
                  "you're reporting; numbers will be slightly optimistic.", flush=True)
        cal_loader = val_loader
        cal_logits = []
        cal_targets = []
        print(f"Fitting lineage temperature on val ({len(cal_loader)} batches, TTA=none)...", flush=True)
        with torch.no_grad():
            for cal_batch in cal_loader:
                cal_images, cal_spatial, cal_lin, _ = cal_batch
                cal_images = cal_images.to(config.DEVICE)
                cal_spatial = cal_spatial.to(config.DEVICE)
                # Calibration always uses fp32 forward — autocast off — so
                # the fitted T is comparable across precision settings.
                cal_out = model(cal_images, spatial=cal_spatial)
                cal_logits.append(cal_out["lineage"].float().cpu())
                cal_targets.append(cal_lin.cpu())
        cal_logits = torch.cat(cal_logits, dim=0).numpy()
        cal_targets = torch.cat(cal_targets, dim=0).numpy()
        effective_temperature = fit_temperature(cal_logits, cal_targets)
        print(f"Auto-fit lineage temperature T = {effective_temperature:.4f} "
              f"(NLL-minimised on val).", flush=True)

    lineage_targets = []
    subtype_targets = []
    lineage_logits = []
    subtype_logits_per_sample = []
    images_for_cam = []
    sample_paths = []

    aux_logits_all = []
    aux_ts_logits_all = []
    flat_logits_all = []
    spatial_late_all = []
    # Match training-time autocast for speed parity. Output logits are kept in
    # the autocast dtype (bf16/fp16); we cast to float32 below before
    # downstream metrics so cross-entropy / softmax stay numerically stable.
    eval_amp_dtype = (
        torch.bfloat16 if args.precision == "bf16"
        else torch.float16 if args.precision == "fp16"
        else None
    )
    eval_amp_ctx = (
        torch.amp.autocast("cuda", dtype=eval_amp_dtype)
        if eval_amp_dtype is not None
        else contextlib.nullcontext()
    )
    print(f"Eval precision: {args.precision} "
          f"(autocast {'on' if eval_amp_dtype is not None else 'off'})", flush=True)
    with torch.no_grad(), eval_amp_ctx:
        for batch_idx, batch in enumerate(val_loader, 1):
            images, spatial, lineage_label_batch, subtype_label_batch = batch
            images = images.to(config.DEVICE)
            spatial = spatial.to(config.DEVICE)
            outputs = _forward_with_tta(model, images, spatial, args.tta)
            # numpy doesn't support bf16/fp16 — force fp32 before CPU transfer.
            lineage_logits.append(outputs["lineage"].float().cpu())
            if "flat_logits" in outputs:
                flat_logits_all.append(outputs["flat_logits"].float().cpu())
            if "aux_immune_stromal" in outputs:
                aux_logits_all.append(outputs["aux_immune_stromal"].float().cpu())
            if "aux_tumour_stromal" in outputs:
                aux_ts_logits_all.append(outputs["aux_tumour_stromal"].float().cpu())
            if "spatial_late_logits" in outputs:
                spatial_late_all.append(outputs["spatial_late_logits"].float().cpu())
            lineage_targets.append(lineage_label_batch.cpu())
            subtype_targets.append(subtype_label_batch.cpu())
            start_idx = (batch_idx - 1) * args.batch_size
            sample_paths.extend([path for path, _, _ in val_dataset.samples[start_idx : start_idx + images.size(0)]])

            per_sample = []
            for i in range(images.size(0)):
                row = {
                    head: outputs["subtype_logits"][head][i].float().cpu().numpy()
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
    spatial_late_logits = torch.cat(spatial_late_all, dim=0).numpy() if spatial_late_all else None
    lineage_targets = torch.cat(lineage_targets, dim=0).numpy()
    subtype_targets = torch.cat(subtype_targets, dim=0).numpy()

    # Step 5 — auto-disable spatial blend if checkpoint has no spatial_late_head.
    spatial_blend_alpha = args.spatial_blend_alpha
    if spatial_blend_alpha > 0.0 and spatial_late_logits is None:
        print("WARNING: --spatial-blend-alpha requested but checkpoint has no spatial_late_head; "
              "disabling spatial blend.", flush=True)
        spatial_blend_alpha = 0.0

    # Step 3 — K+1 OOD detection: use the value already inferred from state_dict.
    subtype_ood_active = bool(args.subtype_ood_class) or bool(arch_knobs["subtype_ood_class"])
    if subtype_ood_active and not args.subtype_ood_class:
        print("Detected K+1 subtype heads in checkpoint — enabling OOD-class drop.", flush=True)

    # Apply auxiliary Immune-vs-Stromal fusion (Step 6: hard or soft mode).
    if args.aux_fusion_threshold > 0.0 and len(aux_logits_all) > 0:
        aux_imm_cat = torch.cat(aux_logits_all, dim=0).numpy()
        lineage_logits = _apply_aux_fusion(
            lineage_logits, aux_imm_cat,
            threshold=args.aux_fusion_threshold,
            class_a_idx=config.LINEAGES.index("Immune"),
            class_b_idx=config.LINEAGES.index("Stromal"),
            mode=args.aux_fusion_mode,
            sharpness=args.aux_fusion_sharpness,
            label="Imm-Str",
        )

    # Plan H: Tumour-vs-Stromal aux fusion (same hard/soft mode).
    if args.aux_tumour_stromal_fusion_threshold > 0.0 and len(aux_ts_logits_all) > 0:
        aux_ts_cat = torch.cat(aux_ts_logits_all, dim=0).numpy()
        lineage_logits = _apply_aux_fusion(
            lineage_logits, aux_ts_cat,
            threshold=args.aux_tumour_stromal_fusion_threshold,
            class_a_idx=config.LINEAGES.index("Tumour"),
            class_b_idx=config.LINEAGES.index("Stromal"),
            mode=args.aux_fusion_mode,
            sharpness=args.aux_fusion_sharpness,
            label="Tum-Str",
        )

    lineage_metrics = compute_lineage_metrics(lineage_logits.numpy(), lineage_targets)
    subtype_metrics = compute_subtype_metrics(
        subtype_logits_per_sample,
        lineage_logits.numpy(),
        lineage_targets,
        subtype_targets,
        routing=args.routing,
        flat_logits=flat_logits,
        flat_blend_weight=flat_blend_weight,
        lineage_temperature=effective_temperature,
        subtype_ood_class=subtype_ood_active,
        spatial_late_logits=spatial_late_logits,
        spatial_blend_alpha=spatial_blend_alpha,
    )
    hierarchical = hierarchical_accuracy_result(
        lineage_logits.numpy(),
        lineage_targets,
        subtype_logits_per_sample,
        subtype_targets,
        routing=args.routing,
        flat_logits=flat_logits,
        flat_blend_weight=flat_blend_weight,
        lineage_temperature=effective_temperature,
        subtype_ood_class=subtype_ood_active,
        spatial_late_logits=spatial_late_logits,
        spatial_blend_alpha=spatial_blend_alpha,
    )

    # ---- Optional per-cell prediction dump (for cross-model agreement) ----
    if args.predictions_out:
        offsets, _total = [], 0
        for _lin in config.LINEAGES:
            offsets.append(_total)
            _total += len(config.SUBTYPE_MAP[_lin])
        gt_flat = np.array(
            [offsets[int(lineage_targets[i])] + int(subtype_targets[i])
             for i in range(len(lineage_targets))], dtype=np.int64,
        )
        pred_flat = np.asarray(subtype_metrics["predictions"], dtype=np.int64)
        # Pull sample paths from the eval dataset. build_loaders returns
        # CellDataset whose .samples is a list of (path, lineage_idx, subtype_idx, ...).
        sample_paths = [str(s[0]) for s in eval_dataset.samples]
        if len(sample_paths) != len(pred_flat):
            print(f"WARNING: dataset samples ({len(sample_paths)}) != preds "
                  f"({len(pred_flat)}); skipping predictions dump.")
        else:
            out_path = Path(args.predictions_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_path,
                     paths=np.array(sample_paths, dtype=object),
                     gt=gt_flat, preds=pred_flat)
            print(f"Saved per-cell predictions → {out_path}")

    print("\nEvaluation Results")
    print("------------------")
    print(f"Lineage macro F1: {lineage_metrics['macro_f1']:.4f}")
    print(f"Lineage balanced accuracy: {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"Lineage top-2 accuracy: {top_k_accuracy(lineage_logits.numpy(), lineage_targets, k=2):.4f}")
    print(f"Subtyped hierarchical accuracy: {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"Hierarchical subset accuracy: lineage={hierarchical['lineage_acc']:.4f}, subtype={hierarchical['subtype_acc']:.4f}")
    print(f"Routing: {args.routing} | flat_blend_weight={flat_blend_weight:.2f} | "
          f"lineage_temperature={effective_temperature:.4f}"
          f"{' (auto-fit)' if args.auto_lineage_temperature else ''}")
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
        fp.write(f"lineage_temperature: {effective_temperature}"
                 f"{' (auto-fit on val)' if args.auto_lineage_temperature else ''}\n")
        fp.write("\nLineage-level recall per subtype:\n")
        for line in breakdown_lines:
            fp.write(line + "\n")

    total_elapsed = time.time() - start_time
    print(f"Saved results to {output_dir}")
    print(f"Saved CAM images to {cam_dir}")
    print(f"Evaluation finished in {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()

