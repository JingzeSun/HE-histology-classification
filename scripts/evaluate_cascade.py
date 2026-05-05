"""End-to-end cascade evaluation: main model + fix-model refinement.

Auto-detects whether the main checkpoint is e2e hierarchical, flat
13-class, or stagewise (4 chained heads) and routes inference
accordingly. The fix-model cascade is identical regardless of main
architecture — fix models operate on raw images and are blind to
whether the trigger came from a flat softmax, e2e lineage→subtype
routing, or stagewise L1→L2 chaining.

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

    # stagewise + cascade — point --weights at the parent dir holding the
    # 4 task subdirs, OR at any single stagewise checkpoint (siblings auto-
    # discovered from its parent's parent).
    python scripts/evaluate_cascade.py \
        --weights saved_models/stagewise \
        --splits-dir pipeline/stagewise/splits \
        --fix-dir saved_models/fix \
        --split val \
        --output results/stagewise/cascade_report.txt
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

STAGEWISE_TASKS = ("l1_lineage", "l2_tumour", "l2_immune", "l2_stromal")
STAGEWISE_L2_BY_LINEAGE = {"Tumour": "l2_tumour", "Immune": "l2_immune", "Stromal": "l2_stromal"}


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


def _resolve_stagewise_dir(weights_path: Path) -> "Path | None":
    """Return the directory holding the 4 stagewise task subdirs, or None."""
    if weights_path.is_dir():
        if all((weights_path / t).is_dir() for t in STAGEWISE_TASKS):
            return weights_path
        return None
    try:
        payload = torch.load(weights_path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("architecture") != "stagewise":
        return None
    parent = weights_path.parent.parent
    if all((parent / t).is_dir() for t in STAGEWISE_TASKS):
        return parent
    return None


def _setup_stagewise_main(args, device, stagewise_dir: Path):
    """Load 4 stagewise heads + build a DataLoader from pipeline/stagewise/splits.

    Returns (loader, models_dict, head_class_names_dict).
    The dataset yields (image_tensor, gt_flat_idx) so it slots into the
    same cascade routing logic as flat / e2e batches.
    """
    import pandas as pd  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415
    from torchvision import transforms  # noqa: PLC0415
    from pipeline.stagewise.model import create_stagewise_model  # noqa: PLC0415

    splits_dir = Path(args.splits_dir or "pipeline/stagewise/splits")
    csv_path = splits_dir / f"{args.split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Stagewise eval needs {csv_path}; run pipeline.stagewise.split first.")
    df = pd.read_csv(csv_path)
    df = df[df["class_name"].isin(SUBTYPE_TO_FLAT)].reset_index(drop=True)
    df["gt_flat_idx"] = df["class_name"].map(SUBTYPE_TO_FLAT).astype(int)

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class _DS(Dataset):
        def __init__(self, frame): self.df = frame
        def __len__(self): return len(self.df)
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            with Image.open(row["filepath"]) as pil:
                img = pil.convert("RGB")
            return eval_tf(img), int(row["gt_flat_idx"])

    loader = DataLoader(_DS(df), batch_size=args.batch_size, shuffle=False, num_workers=0)

    models, head_class_names = {}, {}
    for task in STAGEWISE_TASKS:
        ckpt = torch.load(stagewise_dir / task / "best_checkpoint.pt", map_location=device)
        m = create_stagewise_model(num_classes=ckpt["num_classes"]).to(device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models[task] = m
        head_class_names[task] = list(ckpt["class_names"])
    return loader, models, head_class_names


def _stagewise_batch_preds(stagewise_models, head_class_names, batch, device):
    """Returns (images_on_device, main_flat_array, gt_flat_array) for stagewise batch."""
    images, gt_idx = batch
    images = images.to(device)
    l1_pred = stagewise_models["l1_lineage"](images).argmax(dim=1).cpu().tolist()
    l2_pred = {t: stagewise_models[t](images).argmax(dim=1).cpu().tolist()
               for t in STAGEWISE_L2_BY_LINEAGE.values()}
    l1_names = head_class_names["l1_lineage"]
    B = images.size(0)
    main_flat = np.empty(B, dtype=np.int64)
    for i, lp in enumerate(l1_pred):
        l2_task = STAGEWISE_L2_BY_LINEAGE[l1_names[lp]]
        sub_name = head_class_names[l2_task][l2_pred[l2_task][i]]
        main_flat[i] = SUBTYPE_TO_FLAT[sub_name]
    gt_flat = (gt_idx.cpu().numpy() if torch.is_tensor(gt_idx)
               else np.asarray(gt_idx)).astype(np.int64)
    return images, main_flat, gt_flat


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


def _load_fix_models(fix_dir: Path, device, main_arch: str = "e2e"):
    """Returns: trigger_class_name -> {'model', 'fix_classes', 'fix_name', ...}

    Plan A multi-trigger: a single trained checkpoint can be registered under
    multiple trigger class names if pipeline.fix.configs.FIX_CONFIGS lists more
    than one trigger for that fix-name (e.g. fix_invasive_tumor handles both
    "Invasive_Tumor" and "Prolif_Invasive_Tumor").

    Per-architecture filtering: a fix is loaded only if main_arch is in its
    `enabled_for` list (see pipeline.fix.configs). main_arch is one of
    "flat" / "e2e" / "stagewise" — defaults to "e2e" for legacy callers.
    """
    try:
        from pipeline.fix.configs import FIX_CONFIGS, get_triggers_for
    except ImportError:
        FIX_CONFIGS = {}
        def get_triggers_for(_name, _arch):  # noqa: E306
            return None  # signal "no configs override; fall back to checkpoint trigger"

    out = {}
    skipped_for_arch = []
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

        # Per-architecture trigger resolution (handles both enabled_for + extra
        # triggers in one call). Empty list = disabled for this arch. None means
        # the configs.py import failed; fall back to the checkpoint's saved
        # trigger for backwards compatibility.
        if fix_name in FIX_CONFIGS:
            triggers = get_triggers_for(fix_name, main_arch)
            if not triggers:
                skipped_for_arch.append(fix_name)
                continue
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
    if skipped_for_arch:
        print(f"  skipped (disabled for main_arch={main_arch}): "
              f"{sorted(skipped_for_arch)}",
              file=sys.stderr)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate cascade (main + fix models).")
    p.add_argument("--weights", required=True,
                   help="Path to main best_checkpoint.pt (flat / e2e auto-detected) — or, "
                        "for stagewise, the parent directory holding l1_lineage/, l2_tumour/, "
                        "l2_immune/, l2_stromal/.")
    p.add_argument("--splits-dir", default=None,
                   help="Stagewise only: directory with train.csv/val.csv/test.csv. "
                        "Defaults to pipeline/stagewise/splits.")
    p.add_argument("--fix-dir", required=True, help="Directory containing fix-model subfolders")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--metadata-dir", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output", default=None, help="Path to write the report (also stdout).")
    return p.parse_args()


def _setup_main_model(args, device):
    """Pick the right main-model setup path (stagewise / e2e / flat).

    Returns (mode, loader, main_obj, head_class_names_or_None) where:
      mode = "stagewise" | "e2e" | "flat"
      main_obj is a single nn.Module for flat/e2e, or a dict of 4 nn.Modules
      for stagewise.
    """
    weights_path = Path(args.weights)
    stagewise_dir = _resolve_stagewise_dir(weights_path)
    if stagewise_dir is not None:
        print(f"Main: arch=stagewise (4 heads under {stagewise_dir})", file=sys.stderr)
        loader, models, head_class_names = _setup_stagewise_main(args, device, stagewise_dir)
        return "stagewise", loader, models, head_class_names

    payload = torch.load(weights_path, map_location=device)
    state_dict = (payload["model_state"]
                  if isinstance(payload, dict) and "model_state" in payload else payload)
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
        return "e2e", loader, main_model, None

    print(f"Main: arch=flat, backbone={backbone}, head={head}", file=sys.stderr)
    loader, main_model = _setup_flat_main(args, device, state_dict, backbone, head)
    return "flat", loader, main_model, None


def _apply_fix_to_batch(images, batch_main_flat, batch_gt_flat, fix_models, fix_stats):
    """Run every loaded fix model on the matching subset of the batch and
    return (cascade_pred_array). Mutates fix_stats in place."""
    batch_cascade_flat = batch_main_flat.copy()
    for trigger, bundle in fix_models.items():
        trigger_idx = SUBTYPE_TO_FLAT[trigger]
        mask = batch_main_flat == trigger_idx
        if not mask.any():
            continue
        triggered_pos = np.nonzero(mask)[0]
        triggered_imgs = images[triggered_pos]
        fix_logits = bundle["model"](triggered_imgs)
        fix_pred_local = fix_logits.argmax(dim=1).cpu().numpy()
        refined = np.array([
            SUBTYPE_TO_FLAT[bundle["fix_classes"][int(p)]] for p in fix_pred_local
        ], dtype=np.int64)
        batch_cascade_flat[triggered_pos] = refined

        fix_stats[trigger]["triggered"] += int(mask.sum())
        fix_stats[trigger]["flipped"] += int((refined != batch_main_flat[triggered_pos]).sum())
        main_correct = batch_main_flat[triggered_pos] == batch_gt_flat[triggered_pos]
        cascade_correct = refined == batch_gt_flat[triggered_pos]
        fix_stats[trigger]["rescued"] += int((~main_correct & cascade_correct).sum())
        fix_stats[trigger]["broken"] += int((main_correct & ~cascade_correct).sum())
    return batch_cascade_flat


def _run_cascade_inference(mode, loader, main_obj, head_class_names, fix_models, device):
    """Drive the inference loop for any of the three architectures.

    Returns (gt_flat, main_pred, cascade_pred, fix_stats) as numpy arrays.
    """
    fix_stats = {trigger: {"triggered": 0, "flipped": 0, "rescued": 0, "broken": 0}
                 for trigger in fix_models}
    gt_flat, main_pred, cascade_pred = [], [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            if mode == "stagewise":
                images, batch_main, batch_gt = _stagewise_batch_preds(
                    main_obj, head_class_names, batch, device)
            elif mode == "e2e":
                images, batch_main, batch_gt = _e2e_batch_preds(main_obj, batch, device)
            else:
                images, batch_main, batch_gt = _flat_batch_preds(main_obj, batch, device)

            batch_cascade = _apply_fix_to_batch(images, batch_main, batch_gt,
                                                fix_models, fix_stats)
            gt_flat.extend(batch_gt.tolist())
            main_pred.extend(batch_main.tolist())
            cascade_pred.extend(batch_cascade.tolist())

            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})",
                      file=sys.stderr)
    return (np.array(gt_flat), np.array(main_pred), np.array(cascade_pred), fix_stats)


def _aggregate_metrics(gt, pred):
    labels_list = list(range(N_CLASSES))
    return {
        "acc": accuracy_score(gt, pred),
        "macro": f1_score(gt, pred, labels=labels_list, average="macro", zero_division=0),
        "weighted": f1_score(gt, pred, labels=labels_list, average="weighted", zero_division=0),
        "per_f1": f1_score(gt, pred, labels=labels_list, average=None, zero_division=0),
        "per_p": precision_score(gt, pred, labels=labels_list, average=None, zero_division=0),
        "per_r": recall_score(gt, pred, labels=labels_list, average=None, zero_division=0),
    }


def _build_report(args, weights_path, n_fix_loaded,
                  gt_flat, main_pred, cascade_pred, fix_stats):
    main_m = _aggregate_metrics(gt_flat, main_pred)
    casc_m = _aggregate_metrics(gt_flat, cascade_pred)
    supports = [int((gt_flat == c).sum()) for c in range(N_CLASSES)]

    lines = [
        "=" * 78,
        f"Cascade evaluation  ({args.split} split)",
        f"Main weights: {weights_path}",
        f"Fix dir:      {args.fix_dir}  ({n_fix_loaded} fix models loaded)",
        f"Total samples: {len(gt_flat)}",
        "=" * 78,
        "",
        "Aggregate metrics:",
        f"  {'metric':<20s}  {'main-only':>10s}  {'cascade':>10s}  {'Δ':>8s}",
        f"  {'accuracy':<20s}  {main_m['acc']:>10.4f}  {casc_m['acc']:>10.4f}  "
        f"{(casc_m['acc']-main_m['acc'])*100:>+7.2f}pp",
        f"  {'macro F1':<20s}  {main_m['macro']:>10.4f}  {casc_m['macro']:>10.4f}  "
        f"{(casc_m['macro']-main_m['macro'])*100:>+7.2f}pp",
        f"  {'weighted F1':<20s}  {main_m['weighted']:>10.4f}  {casc_m['weighted']:>10.4f}  "
        f"{(casc_m['weighted']-main_m['weighted'])*100:>+7.2f}pp",
        "",
        "Per-class F1 (main-only → cascade):",
        f"  {'class':<25s}  {'support':>8s}  {'main F1':>8s}  {'cas F1':>8s}  {'Δ':>8s}  "
        f"{'main P':>7s}  {'cas P':>7s}  {'main R':>7s}  {'cas R':>7s}",
    ]
    for c, name in enumerate(ALL_SUBTYPES):
        delta = (casc_m["per_f1"][c] - main_m["per_f1"][c]) * 100
        marker = " ←" if abs(delta) >= 1.0 else ""
        lines.append(
            f"  {name:<25s}  {supports[c]:>8d}  "
            f"{main_m['per_f1'][c]:>8.4f}  {casc_m['per_f1'][c]:>8.4f}  {delta:>+7.2f}pp  "
            f"{main_m['per_p'][c]:>7.3f}  {casc_m['per_p'][c]:>7.3f}  "
            f"{main_m['per_r'][c]:>7.3f}  {casc_m['per_r'][c]:>7.3f}{marker}"
        )

    lines += ["",
              "=" * 78,
              "Per-fix-model breakdown:",
              "=" * 78,
              f"  {'trigger class':<25s}  {'triggered':>10s}  {'flipped':>8s}  "
              f"{'rescued':>8s}  {'broken':>8s}  {'net':>8s}"]
    for trigger, stats in sorted(fix_stats.items(), key=lambda kv: -kv[1]["triggered"]):
        net = stats["rescued"] - stats["broken"]
        if net > 0:
            marker = "  ✓ helpful"
        elif net < 0:
            marker = "  ✗ harmful"
        else:
            marker = ""
        lines.append(
            f"  {trigger:<25s}  {stats['triggered']:>10d}  {stats['flipped']:>8d}  "
            f"{stats['rescued']:>8d}  {stats['broken']:>8d}  {net:>+8d}{marker}"
        )
    lines += ["",
              "Where:",
              "  triggered = # samples on which main predicted the fix-trigger class",
              "  flipped   = # of those where the fix model produced a different class",
              "  rescued   = # main was wrong AND cascade is correct (a true save)",
              "  broken    = # main was correct AND cascade is wrong (a regression)",
              "  net       = rescued − broken (positive = fix is doing net good)"]
    return "\n".join(lines)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", file=sys.stderr)

    mode, loader, main_obj, head_class_names = _setup_main_model(args, device)
    print(f"Loader: {args.split} | {len(loader)} batches", file=sys.stderr)

    fix_models = _load_fix_models(Path(args.fix_dir), device, main_arch=mode)
    print(f"Loaded {len(fix_models)} fix-trigger entries (main_arch={mode}): "
          f"{sorted(fix_models)}", file=sys.stderr)

    gt_flat, main_pred, cascade_pred, fix_stats = _run_cascade_inference(
        mode, loader, main_obj, head_class_names, fix_models, device)

    report = _build_report(args, Path(args.weights), len(fix_models),
                           gt_flat, main_pred, cascade_pred, fix_stats)
    print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nSaved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
