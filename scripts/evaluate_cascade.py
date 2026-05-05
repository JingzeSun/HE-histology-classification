"""End-to-end cascade evaluation: main model + fix-model refinement.

Auto-detects whether the main checkpoint is e2e hierarchical or flat
13-class and routes inference accordingly. The fix-model cascade is
identical regardless of main architecture — fix models operate on raw
images and are blind to whether the trigger came from a flat softmax
or an e2e lineage→subtype routing.

Compares:
  * main-only predictions
  * cascade predictions (main → if pred matches a fix trigger, override with fix model output)

Reports:
  * aggregate metrics (accuracy, macro F1) for both main-only and cascade
  * per-class F1 delta
  * per-fix-model statistics:
      - trigger count        (how many samples activated the fix)
      - flip count           (how many predictions actually changed)
      - rescue count         (wrong → correct flips)
      - regression count     (correct → wrong flips)
      - net rescue           (rescue − regression)

Usage:
    # e2e v4 + cascade
    python scripts/evaluate_cascade.py \
        --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
        --fix-dir saved_models/fix \
        --split val \
        --metadata-dir Data/metadata_code \
        --output results/e2e/vit_b128_v4_aux/cascade_report.txt

    # flat v2 + cascade
    python scripts/evaluate_cascade.py \
        --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
        --fix-dir saved_models/fix \
        --split val \
        --metadata-dir Data/metadata_code \
        --output results/flat/vit_b128_v2_weights/cascade_report.txt
"""
import argparse
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.fix.model import create_fix_model  # noqa: E402


ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
N_CLASSES = len(ALL_SUBTYPES)
SUBTYPE_TO_FLAT = {name: i for i, name in enumerate(ALL_SUBTYPES)}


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


def _detect_architecture(state_dict) -> str:
    """Return 'e2e' if checkpoint has lineage + subtype heads, else 'flat'."""
    for k in state_dict:
        if k.startswith("subtype_heads.") or k.startswith("lineage_head."):
            return "e2e"
    return "flat"


def _detect_head(state_dict, architecture: str) -> str:
    if architecture == "e2e":
        for k in state_dict:
            if re.match(r"^subtype_heads\.lineage_\d+\.0\.weight$", k):
                return "mlp"
        return "linear"
    # flat
    for k in state_dict:
        if re.match(r"^classifier\.0\.weight$", k):
            return "mlp"
    return "linear"


def _setup_e2e_main(args, device, state_dict, backbone, head, spatial_dim, use_spatial, use_shape):
    from pipeline.lib.data_utils import build_loaders
    from pipeline.e2e.models import create_model

    _, val_loader, test_loader, lineages, subtype_counts, _ = build_loaders(
        batch_size=args.batch_size,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={"metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None},
        use_spatial_features=use_spatial,
        use_shape_features=use_shape,
    )
    loader = val_loader if args.split == "val" else test_loader

    main_model = create_model(
        backbone, num_lineages=len(lineages), subtype_counts=subtype_counts,
        mlp_head=(head == "mlp"), spatial_dim=spatial_dim,
    ).to(device)
    try:
        main_model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        main_model.load_state_dict(state_dict, strict=False)
    main_model.eval()
    return loader, main_model


def _setup_flat_main(args, device, state_dict, backbone, head):
    # flat/ uses bare imports; mirror its sys.path bootstrap.
    flat_dir = _PROJECT_ROOT / "flat"
    sys.path = [p for p in sys.path if Path(p).resolve() != flat_dir]
    sys.path.insert(0, str(flat_dir))
    import config as flat_cfg  # noqa: E402
    from data_utils import build_flat_loaders  # noqa: E402
    from models import create_flat_model  # noqa: E402

    _, val_loader, test_loader, _ = build_flat_loaders(
        batch_size=args.batch_size,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={"metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None},
    )
    loader = val_loader if args.split == "val" else test_loader

    num_classes = getattr(flat_cfg, "FLAT_NUM_CLASSES", N_CLASSES)
    main_model = create_flat_model(backbone, num_classes=num_classes,
                                   mlp_head=(head == "mlp")).to(device)
    try:
        main_model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        main_model.load_state_dict(state_dict, strict=False)
    main_model.eval()
    return loader, main_model


def _e2e_batch_preds(main_model, batch, device):
    """Returns (images_on_device, main_flat_array, gt_flat_array) for e2e batch."""
    images, spatial, lineage_lbl, sub_lbl_local = batch
    images = images.to(device)
    spatial = spatial.to(device)
    outputs = main_model(images, spatial=spatial)
    lineage_pred = outputs["lineage"].argmax(dim=1)
    B = images.size(0)
    main_flat = np.empty(B, dtype=np.int64)
    gt_flat = np.empty(B, dtype=np.int64)
    for i in range(B):
        lp = int(lineage_pred[i].item())
        sub_pred_local = int(outputs["subtype_logits"][f"lineage_{lp}"][i].argmax().item())
        main_flat[i] = _flat_label(lp, sub_pred_local)
        gt_flat[i] = _flat_label(int(lineage_lbl[i].item()), int(sub_lbl_local[i].item()))
    return images, main_flat, gt_flat


def _flat_batch_preds(main_model, batch, device):
    """Returns (images_on_device, main_flat_array, gt_flat_array) for flat batch."""
    images, labels = batch
    images = images.to(device)
    logits = main_model(images)
    main_flat = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
    gt_flat = (labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)).astype(np.int64)
    return images, main_flat, gt_flat


def _load_fix_models(fix_dir: Path, device):
    """Returns: trigger_class_name -> {'model', 'fix_classes', 'fix_name', ...}

    Plan A multi-trigger: a single trained checkpoint can be registered under
    multiple trigger class names if pipeline.fix.configs.FIX_CONFIGS lists more
    than one trigger for that fix-name (e.g. fix_invasive_tumor handles both
    "Invasive_Tumor" and "Prolif_Invasive_Tumor").
    """
    try:
        from pipeline.fix.configs import FIX_CONFIGS
    except ImportError:
        FIX_CONFIGS = {}

    out = {}
    if not fix_dir.exists():
        print(f"WARNING: fix_dir {fix_dir} not found.", file=sys.stderr)
        return out
    for sub in sorted(fix_dir.iterdir()):
        if not sub.is_dir():
            continue
        ckpt = sub / "best_checkpoint.pt"
        if not ckpt.exists():
            continue
        payload = torch.load(ckpt, map_location=device)
        primary_trigger = payload.get("trigger")
        fix_classes = payload.get("fix_classes")
        backbone = payload.get("backbone", "vit")
        head = payload.get("head", "linear")
        fix_name = payload.get("fix_name", sub.name)
        if not primary_trigger or not fix_classes:
            print(f"  skipping {ckpt} — missing trigger/fix_classes metadata", file=sys.stderr)
            continue

        # Source-of-truth lookup for multi-trigger support.
        # If configs.py has an entry for this fix_name, configs is authoritative
        # (so users can disable a trigger by removing it from the list, e.g. drop
        # "Invasive_Tumor" to keep only Plan A's Prolif trigger). Only fall back
        # to the checkpoint's stored primary_trigger if configs has no entry.
        if fix_name in FIX_CONFIGS:
            cfg_trigger = FIX_CONFIGS[fix_name]["trigger"]
            triggers = [cfg_trigger] if isinstance(cfg_trigger, str) else list(cfg_trigger)
        else:
            triggers = [primary_trigger]

        model = create_fix_model(backbone, num_classes=len(fix_classes),
                                 mlp_head=(head == "mlp")).to(device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        bundle = {
            "model": model,
            "fix_classes": fix_classes,
            "fix_name": fix_name,
            "best_score": payload.get("best_f1", float("nan")),
            "triggers": triggers,
        }
        for t in triggers:
            out[t] = bundle
        extra = f" (+{len(triggers)-1} aliased trigger{'s' if len(triggers) > 2 else ''})" \
            if len(triggers) > 1 else ""
        print(f"  loaded fix model '{fix_name}' triggers={triggers}"
              f" best_f1={payload.get('best_f1', 'nan'):.4f}{extra}",
              file=sys.stderr)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate cascade (main + fix models).")
    p.add_argument("--weights", required=True,
                   help="Path to main best_checkpoint.pt (flat or e2e — auto-detected)")
    p.add_argument("--fix-dir", required=True, help="Directory containing fix-model subfolders")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--metadata-dir", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output", default=None, help="Path to write the report (also stdout).")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", file=sys.stderr)

    # ---- Load main checkpoint + auto-detect architecture ----
    weights_path = Path(args.weights)
    payload = torch.load(weights_path, map_location=device)
    state_dict = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    architecture = _detect_architecture(state_dict)
    backbone = _detect_backbone(state_dict)
    head = _detect_head(state_dict, architecture)

    if architecture == "e2e":
        spatial_dim = _detect_spatial_dim(state_dict)
        use_spatial = spatial_dim in (5, 12)
        use_shape = spatial_dim in (7, 12)
        print(f"Main: arch=e2e, backbone={backbone}, head={head}, spatial_dim={spatial_dim}",
              file=sys.stderr)
        loader, main_model = _setup_e2e_main(args, device, state_dict, backbone, head,
                                             spatial_dim, use_spatial, use_shape)
    else:
        print(f"Main: arch=flat, backbone={backbone}, head={head}", file=sys.stderr)
        loader, main_model = _setup_flat_main(args, device, state_dict, backbone, head)

    print(f"Loader: {args.split} | {len(loader)} batches", file=sys.stderr)

    # ---- Load fix models ----
    fix_models = _load_fix_models(Path(args.fix_dir), device)
    print(f"Loaded {len(fix_models)} fix models: {sorted(fix_models)}", file=sys.stderr)

    # ---- Inference loop with cascade ----
    gt_flat, main_pred, cascade_pred = [], [], []
    fix_stats = {trigger: {"triggered": 0, "flipped": 0, "rescued": 0, "broken": 0}
                 for trigger in fix_models}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            if architecture == "e2e":
                images, batch_main_flat, batch_gt_flat = _e2e_batch_preds(main_model, batch, device)
            else:
                images, batch_main_flat, batch_gt_flat = _flat_batch_preds(main_model, batch, device)

            # Cascade: for each fix trigger, find samples where main predicted that class
            batch_cascade_flat = batch_main_flat.copy()
            for trigger, bundle in fix_models.items():
                trigger_idx = SUBTYPE_TO_FLAT[trigger]
                mask = batch_main_flat == trigger_idx
                if not mask.any():
                    continue
                triggered_pos = np.where(mask)[0]
                triggered_imgs = images[triggered_pos]
                fix_logits = bundle["model"](triggered_imgs)
                fix_pred_local = fix_logits.argmax(dim=1).cpu().numpy()
                # Map local fix_classes index → flat label
                refined = np.array([
                    SUBTYPE_TO_FLAT[bundle["fix_classes"][int(p)]]
                    for p in fix_pred_local
                ], dtype=np.int64)
                batch_cascade_flat[triggered_pos] = refined

                # Update fix stats
                fix_stats[trigger]["triggered"] += int(mask.sum())
                flipped = refined != batch_main_flat[triggered_pos]
                fix_stats[trigger]["flipped"] += int(flipped.sum())
                # Rescue / regression
                main_correct = batch_main_flat[triggered_pos] == batch_gt_flat[triggered_pos]
                cascade_correct = refined == batch_gt_flat[triggered_pos]
                fix_stats[trigger]["rescued"] += int((~main_correct & cascade_correct).sum())
                fix_stats[trigger]["broken"] += int((main_correct & ~cascade_correct).sum())

            gt_flat.extend(batch_gt_flat.tolist())
            main_pred.extend(batch_main_flat.tolist())
            cascade_pred.extend(batch_cascade_flat.tolist())

            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})",
                      file=sys.stderr)

    gt_flat = np.array(gt_flat)
    main_pred = np.array(main_pred)
    cascade_pred = np.array(cascade_pred)

    # ---- Build the report ----
    labels_list = list(range(N_CLASSES))
    main_acc = accuracy_score(gt_flat, main_pred)
    cascade_acc = accuracy_score(gt_flat, cascade_pred)
    main_macro = f1_score(gt_flat, main_pred, labels=labels_list, average="macro", zero_division=0)
    cascade_macro = f1_score(gt_flat, cascade_pred, labels=labels_list, average="macro", zero_division=0)
    main_weighted = f1_score(gt_flat, main_pred, labels=labels_list, average="weighted", zero_division=0)
    cascade_weighted = f1_score(gt_flat, cascade_pred, labels=labels_list, average="weighted", zero_division=0)
    main_per = f1_score(gt_flat, main_pred, labels=labels_list, average=None, zero_division=0)
    cascade_per = f1_score(gt_flat, cascade_pred, labels=labels_list, average=None, zero_division=0)
    main_prec = precision_score(gt_flat, main_pred, labels=labels_list, average=None, zero_division=0)
    cascade_prec = precision_score(gt_flat, cascade_pred, labels=labels_list, average=None, zero_division=0)
    main_rec = recall_score(gt_flat, main_pred, labels=labels_list, average=None, zero_division=0)
    cascade_rec = recall_score(gt_flat, cascade_pred, labels=labels_list, average=None, zero_division=0)
    supports = [int((gt_flat == c).sum()) for c in labels_list]

    lines = []
    lines.append("=" * 78)
    lines.append(f"Cascade evaluation  ({args.split} split)")
    lines.append(f"Main weights: {weights_path}")
    lines.append(f"Fix dir:      {args.fix_dir}  ({len(fix_models)} fix models loaded)")
    lines.append(f"Total samples: {len(gt_flat)}")
    lines.append("=" * 78)
    lines.append("")

    # Aggregate metrics
    lines.append("Aggregate metrics:")
    lines.append(f"  {'metric':<20s}  {'main-only':>10s}  {'cascade':>10s}  {'Δ':>8s}")
    lines.append(f"  {'accuracy':<20s}  {main_acc:>10.4f}  {cascade_acc:>10.4f}  {(cascade_acc-main_acc)*100:>+7.2f}pp")
    lines.append(f"  {'macro F1':<20s}  {main_macro:>10.4f}  {cascade_macro:>10.4f}  {(cascade_macro-main_macro)*100:>+7.2f}pp")
    lines.append(f"  {'weighted F1':<20s}  {main_weighted:>10.4f}  {cascade_weighted:>10.4f}  {(cascade_weighted-main_weighted)*100:>+7.2f}pp")
    lines.append("")

    # Per-class F1 delta
    lines.append("Per-class F1 (main-only → cascade):")
    lines.append(f"  {'class':<25s}  {'support':>8s}  {'main F1':>8s}  {'cas F1':>8s}  {'Δ':>8s}  {'main P':>7s}  {'cas P':>7s}  {'main R':>7s}  {'cas R':>7s}")
    for c, name in enumerate(ALL_SUBTYPES):
        delta = (cascade_per[c] - main_per[c]) * 100
        marker = " ←" if abs(delta) >= 1.0 else ""
        lines.append(
            f"  {name:<25s}  {supports[c]:>8d}  "
            f"{main_per[c]:>8.4f}  {cascade_per[c]:>8.4f}  {delta:>+7.2f}pp  "
            f"{main_prec[c]:>7.3f}  {cascade_prec[c]:>7.3f}  "
            f"{main_rec[c]:>7.3f}  {cascade_rec[c]:>7.3f}{marker}"
        )
    lines.append("")

    # Per-fix breakdown
    lines.append("=" * 78)
    lines.append("Per-fix-model breakdown:")
    lines.append("=" * 78)
    lines.append(f"  {'trigger class':<25s}  {'triggered':>10s}  {'flipped':>8s}  "
                 f"{'rescued':>8s}  {'broken':>8s}  {'net':>8s}")
    for trigger, stats in sorted(fix_stats.items(),
                                  key=lambda kv: -kv[1]["triggered"]):
        net = stats["rescued"] - stats["broken"]
        marker = "  ✓ helpful" if net > 0 else ("  ✗ harmful" if net < 0 else "")
        lines.append(
            f"  {trigger:<25s}  {stats['triggered']:>10d}  {stats['flipped']:>8d}  "
            f"{stats['rescued']:>8d}  {stats['broken']:>8d}  {net:>+8d}{marker}"
        )
    lines.append("")
    lines.append("Where:")
    lines.append("  triggered = # samples on which main predicted the fix-trigger class")
    lines.append("  flipped   = # of those where the fix model produced a different class")
    lines.append("  rescued   = # main was wrong AND cascade is correct (a true save)")
    lines.append("  broken    = # main was correct AND cascade is wrong (a regression)")
    lines.append("  net       = rescued − broken (positive = fix is doing net good)")

    report = "\n".join(lines)
    print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nSaved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
