"""For each predicted subtype, list the actual GT distribution.

Usage:
    python scripts/analyze_prediction_errors.py \
        --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
        --split val \
        --output results/e2e/vit_b128_v4_aux/error_analysis.txt

What it does:
  1. Loads the e2e checkpoint, runs inference on val (or test) split.
  2. Builds the (GT, Pred) confusion matrix.
  3. Pivots to a "by-prediction" view: for each predicted class c, prints
     - n_pred  (how many cells the model predicted as c)
     - precision = P(GT=c | Pred=c)
     - top-K GT labels with conditional probability P(GT=k | Pred=c)
  4. Ranks the predicted classes by total prediction count and prints
     the worst (lowest precision) first within the top-K most-predicted.

This output drives the design of "fix sub-models" — for each predicted
class with low precision, the most-confused GTs become the candidate
classes for a specialised second-stage classifier.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.data_utils import build_loaders  # noqa: E402
from pipeline.e2e.models import create_model  # noqa: E402


ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
N_CLASSES = len(ALL_SUBTYPES)


def _flat_label(lineage_idx: int, sub_local_idx: int) -> int:
    offset = sum(len(cfg.SUBTYPE_MAP[cfg.LINEAGES[i]]) for i in range(lineage_idx))
    return offset + sub_local_idx


def _detect_spatial_dim(state_dict) -> int:
    for k, v in state_dict.items():
        if k.startswith("spatial_encoder.") and k.endswith(".weight") and v.ndim == 2:
            return int(v.shape[1])
    return 0


def _detect_backbone(state_dict) -> str:
    keys = list(state_dict.keys())
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder.") for k in keys):
        return "vit"
    if any(k.startswith("backbone.features.") for k in keys):
        return "mobilenet"
    return "resnet"


def _detect_head(state_dict) -> str:
    import re
    for k in state_dict:
        if re.match(r"^subtype_heads\.lineage_\d+\.0\.weight$", k):
            return "mlp"
    return "linear"


def main():
    ap = argparse.ArgumentParser(description="Per-prediction GT distribution analysis.")
    ap.add_argument("--weights", required=True, help="Path to best_checkpoint.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    ap.add_argument("--metadata-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=5,
                    help="Show top-K GT classes per predicted class.")
    ap.add_argument("--top-n-predicted", type=int, default=None,
                    help="Show analysis for the N most-frequently-predicted classes. "
                         "Default: all 13 subtypes.")
    ap.add_argument("--output", default=None, help="Optional path to also write the report.")
    args = ap.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(weights_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", file=sys.stderr)

    payload = torch.load(weights_path, map_location=device)
    state_dict = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    backbone = _detect_backbone(state_dict)
    head = _detect_head(state_dict)
    spatial_dim = _detect_spatial_dim(state_dict)
    use_spatial = spatial_dim in (5, 12)
    use_shape = spatial_dim in (7, 12)
    print(f"Detected: backbone={backbone}, head={head}, spatial_dim={spatial_dim}", file=sys.stderr)

    _, val_loader, test_loader, lineages, subtype_counts, _ = build_loaders(
        batch_size=args.batch_size,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={"metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None},
        use_spatial_features=use_spatial,
        use_shape_features=use_shape,
    )
    loader = val_loader if args.split == "val" else test_loader
    print(f"Loader: {args.split} | {len(loader)} batches", file=sys.stderr)

    model = create_model(
        backbone,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(head == "mlp"),
        spatial_dim=spatial_dim,
    ).to(device)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Lenient load: missing={len(missing)} unexpected={len(unexpected)}", file=sys.stderr)
    model.eval()

    # ----- Inference loop -----
    gt_flat = []
    pred_flat = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            images, spatial, lineage_lbl, subtype_lbl_local = batch
            images = images.to(device)
            spatial = spatial.to(device)
            outputs = model(images, spatial=spatial)
            lineage_pred = outputs["lineage"].argmax(dim=1)        # (B,)
            for i in range(images.size(0)):
                lp = int(lineage_pred[i].item())
                head_name = f"lineage_{lp}"
                sub_pred_local = int(outputs["subtype_logits"][head_name][i].argmax().item())
                pred_flat.append(_flat_label(lp, sub_pred_local))
                gt_flat.append(_flat_label(int(lineage_lbl[i].item()), int(subtype_lbl_local[i].item())))
            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})", file=sys.stderr)

    gt_flat = np.array(gt_flat, dtype=np.int64)
    pred_flat = np.array(pred_flat, dtype=np.int64)
    print(f"Total samples: {len(gt_flat)}", file=sys.stderr)

    # ----- Build confusion matrix -----
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)  # rows=GT, cols=Pred
    for g, p in zip(gt_flat, pred_flat):
        cm[g, p] += 1

    # ----- Per-prediction analysis -----
    pred_counts = cm.sum(axis=0)        # n_predicted per class
    rank = np.argsort(pred_counts)[::-1]
    n_to_show = args.top_n_predicted if args.top_n_predicted is not None else N_CLASSES
    top_n = rank[:n_to_show]

    lines = []
    lines.append("=" * 78)
    lines.append(f"Per-Prediction GT Distribution Analysis  ({args.split} split)")
    lines.append(f"Weights: {weights_path}")
    lines.append(f"Total samples: {len(gt_flat)}")
    lines.append("=" * 78)
    lines.append("")
    if args.top_n_predicted is None:
        lines.append(f"Showing all {N_CLASSES} subtypes (sorted by prediction count, desc):")
    else:
        lines.append(f"Showing the top-{args.top_n_predicted} most-frequently-predicted subtypes:")
    lines.append("")

    fix_candidates = []
    for c in top_n:
        cname = ALL_SUBTYPES[c]
        n_pred = int(pred_counts[c])
        if n_pred == 0:
            continue
        col = cm[:, c]                  # GT distribution given Pred=c
        precision = float(col[c]) / n_pred
        wrong_rate = 1.0 - precision

        # GT classes most likely WHEN model predicts c
        order = np.argsort(col)[::-1]
        top_k = order[: args.top_k + 1]  # +1 in case the correct class is dominant we still show K alternatives

        lines.append("-" * 78)
        lines.append(f"Predicted: {cname:<25s}  n_predicted = {n_pred:>5d}  "
                     f"precision = {precision:.3f}  (wrong = {wrong_rate*100:.1f}%)")
        lines.append("")
        lines.append(f"  Actual GT distribution when model predicts '{cname}':")
        running_alternatives = []
        for k in top_k:
            kname = ALL_SUBTYPES[int(k)]
            n_gt = int(col[k])
            if n_gt == 0:
                continue
            frac = n_gt / n_pred
            marker = "  ✓ correct" if k == c else ""
            lines.append(f"    {kname:<28s}  {n_gt:>5d}  ({frac*100:>5.1f}%){marker}")
            if k != c:
                running_alternatives.append((kname, n_gt, frac))

        # Note: a "fix model" for c would discriminate among c + the most common
        # alternatives. Pick those with at least 5% mass.
        sig_alt = [(n, c2, f) for (n, c2, f) in running_alternatives if f >= 0.05]
        if sig_alt and wrong_rate >= 0.20:
            target_classes = [cname] + [n for (n, _, _) in sig_alt]
            fix_candidates.append({
                "predicted": cname,
                "n_predicted": n_pred,
                "precision": precision,
                "fix_classes": target_classes,
            })
            lines.append("")
            lines.append(f"  → fix_{cname.lower().replace('+', 'pos').replace('-', '').replace(' ', '_')}: "
                         f"discriminator among {target_classes}")
        lines.append("")

    # Summary table at the end
    lines.append("=" * 78)
    lines.append("Recommended fix-model candidates (sorted by impact = n_pred × wrong_rate):")
    lines.append("=" * 78)
    fix_candidates.sort(key=lambda d: d["n_predicted"] * (1 - d["precision"]), reverse=True)
    lines.append(f"{'Predicted':<25s}  {'n_pred':>6s}  {'prec':>6s}  {'impact':>6s}  fix classes")
    for fc in fix_candidates:
        impact = int(fc["n_predicted"] * (1 - fc["precision"]))
        cls_str = " | ".join(fc["fix_classes"])
        lines.append(f"{fc['predicted']:<25s}  {fc['n_predicted']:>6d}  "
                     f"{fc['precision']:>6.3f}  {impact:>6d}  {cls_str}")

    report = "\n".join(lines)
    print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nSaved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
