"""For each predicted subtype, list the actual GT distribution.

Auto-detects whether the checkpoint is e2e hierarchical, flat 13-class,
or stagewise (L1 + 3 L2 heads chained) and routes inference accordingly.

Usage:
    # e2e
    python scripts/analyze_prediction_errors.py \
        --weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
        --split val \
        --output results/e2e/vit_b128_v4_aux/error_analysis.txt

    # flat
    python scripts/analyze_prediction_errors.py \
        --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
        --split val \
        --output results/flat/vit_b128_v2_weights/error_analysis.txt

    # stagewise — point --weights at the parent dir holding the 4 task subdirs,
    # OR at any single stagewise checkpoint (siblings auto-discovered).
    python scripts/analyze_prediction_errors.py \
        --weights saved_models/stagewise \
        --splits-dir pipeline/stagewise/splits \
        --split val \
        --output results/stagewise/error_analysis.txt

What it does:
  1. Loads the checkpoint (e2e or flat), runs inference on val (or test) split.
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
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402


ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
SUBTYPE_TO_FLAT_IDX = {name: i for i, name in enumerate(ALL_SUBTYPES)}
N_CLASSES = len(ALL_SUBTYPES)

STAGEWISE_TASKS = ("l1_lineage", "l2_tumour", "l2_immune", "l2_stromal")
STAGEWISE_L2_BY_LINEAGE = {"Tumour": "l2_tumour", "Immune": "l2_immune", "Stromal": "l2_stromal"}


def _flat_label(lineage_idx: int, sub_local_idx: int) -> int:
    offset = sum(len(cfg.SUBTYPE_MAP[cfg.LINEAGES[i]]) for i in range(lineage_idx))
    return offset + sub_local_idx


def _detect_architecture(state_dict) -> str:
    """Return 'e2e' if checkpoint has lineage + subtype heads, else 'flat'."""
    for k in state_dict:
        if k.startswith("subtype_heads.") or k.startswith("lineage_head."):
            return "e2e"
    return "flat"


def _resolve_stagewise_dir(weights_path: Path) -> "Path | None":
    """Return the directory holding the 4 stagewise task subdirs, or None.

    Accepts either a directory containing l1_lineage/, l2_tumour/, l2_immune/,
    l2_stromal/ — or a single .pt file whose payload metadata says
    architecture='stagewise' (siblings auto-discovered from the parent's parent).
    """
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


def _detect_head(state_dict, architecture: str) -> str:
    if architecture == "e2e":
        for k in state_dict:
            if re.match(r"^subtype_heads\.lineage_\d+\.0\.weight$", k):
                return "mlp"
        return "linear"
    # flat: classifier.weight (linear) vs classifier.0.weight (mlp Sequential)
    for k in state_dict:
        if re.match(r"^classifier\.0\.weight$", k):
            return "mlp"
    return "linear"


def _lenient_load(model, state_dict):
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Lenient load: missing={len(missing)} unexpected={len(unexpected)}",
              file=sys.stderr)


def _run_e2e(state_dict, args, device, backbone, head, spatial_dim, use_spatial, use_shape):
    """Inference loop for hierarchical e2e checkpoints. Returns (gt_flat, pred_flat) lists."""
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
    print(f"Loader (e2e): {args.split} | {len(loader)} batches", file=sys.stderr)

    model = create_model(
        backbone, num_lineages=len(lineages), subtype_counts=subtype_counts,
        mlp_head=(head == "mlp"), spatial_dim=spatial_dim,
    ).to(device)
    _lenient_load(model, state_dict)
    model.eval()

    gt_flat, pred_flat = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            images, spatial, lineage_lbl, subtype_lbl_local = batch
            images = images.to(device)
            spatial = spatial.to(device)
            outputs = model(images, spatial=spatial)
            lineage_pred = outputs["lineage"].argmax(dim=1)
            for i in range(images.size(0)):
                lp = int(lineage_pred[i].item())
                sub_pred_local = int(outputs["subtype_logits"][f"lineage_{lp}"][i].argmax().item())
                pred_flat.append(_flat_label(lp, sub_pred_local))
                gt_flat.append(_flat_label(int(lineage_lbl[i].item()),
                                           int(subtype_lbl_local[i].item())))
            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})",
                      file=sys.stderr)
    return gt_flat, pred_flat


def _run_stagewise(args, device, stagewise_dir: Path):
    """Inference loop for stagewise (L1 + 3 L2 chained). Returns (gt_flat, pred_flat)."""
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
    df = df[df["class_name"].isin(SUBTYPE_TO_FLAT_IDX)].reset_index(drop=True)
    df["gt_flat_idx"] = df["class_name"].map(SUBTYPE_TO_FLAT_IDX).astype(int)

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
    print(f"Loader (stagewise): {args.split} | {len(loader)} batches", file=sys.stderr)

    # Load all 4 heads.
    heads, head_class_names = {}, {}
    for task in STAGEWISE_TASKS:
        ckpt = torch.load(stagewise_dir / task / "best_checkpoint.pt", map_location=device)
        m = create_stagewise_model(num_classes=ckpt["num_classes"]).to(device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        heads[task] = m
        head_class_names[task] = list(ckpt["class_names"])
    l1_names = head_class_names["l1_lineage"]

    gt_flat, pred_flat = [], []
    with torch.no_grad():
        for batch_idx, (images, gt_idx) in enumerate(loader, 1):
            images = images.to(device)
            l1_pred = heads["l1_lineage"](images).argmax(dim=1).cpu().tolist()
            # Run all 3 L2 heads on the full batch, then index per row by predicted lineage.
            l2_pred = {t: heads[t](images).argmax(dim=1).cpu().tolist()
                       for t in STAGEWISE_L2_BY_LINEAGE.values()}
            for i, lp in enumerate(l1_pred):
                lineage_name = l1_names[lp]
                l2_task = STAGEWISE_L2_BY_LINEAGE[lineage_name]
                sub_name = head_class_names[l2_task][l2_pred[l2_task][i]]
                pred_flat.append(SUBTYPE_TO_FLAT_IDX[sub_name])
                gt_flat.append(int(gt_idx[i].item()))
            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})",
                      file=sys.stderr)
    return gt_flat, pred_flat


def _run_flat(state_dict, args, device, backbone, head):
    """Inference loop for flat 13-class checkpoints. Returns (gt_flat, pred_flat) lists."""
    # flat/ uses bare imports (`import config`, `from data_utils import ...`, `from models import ...`)
    # mirroring the sys.path bootstrap that flat/run_train.py does. We must replicate that
    # before importing flat's modules, otherwise flat/data_utils.py:20 fails with
    # `ModuleNotFoundError: No module named 'config'`.
    flat_dir = _PROJECT_ROOT / "flat"
    flat_str = str(flat_dir)
    sys.path = [p for p in sys.path if Path(p).resolve() != flat_dir]
    sys.path.insert(0, flat_str)

    # The three imports below resolve to flat/config.py, flat/data_utils.py,
    # flat/models/__init__.py because flat/ was just pushed onto sys.path[0].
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
    print(f"Loader (flat): {args.split} | {len(loader)} batches", file=sys.stderr)

    num_classes = getattr(flat_cfg, "FLAT_NUM_CLASSES", N_CLASSES)

    model = create_flat_model(backbone, num_classes=num_classes,
                              mlp_head=(head == "mlp")).to(device)
    _lenient_load(model, state_dict)
    model.eval()

    gt_flat, pred_flat = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            images, labels = batch                              # flat dataset returns (image, flat_label)
            images = images.to(device)
            logits = model(images)                              # (B, num_classes)
            pred = logits.argmax(dim=1).cpu().tolist()
            tgt = labels.cpu().tolist() if torch.is_tensor(labels) else list(labels)
            pred_flat.extend(pred)
            gt_flat.extend(tgt)
            if batch_idx % 20 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)}  (samples={len(gt_flat)})",
                      file=sys.stderr)
    return gt_flat, pred_flat


def _dispatch_inference(weights_path: Path, args, device):
    """Pick the right inference path (stagewise / e2e / flat) and run it."""
    stagewise_dir = _resolve_stagewise_dir(weights_path)
    if stagewise_dir is not None:
        print(f"Detected: arch=stagewise (4 heads under {stagewise_dir})", file=sys.stderr)
        return _run_stagewise(args, device, stagewise_dir)

    payload = torch.load(weights_path, map_location=device)
    state_dict = (payload["model_state"]
                  if isinstance(payload, dict) and "model_state" in payload else payload)
    architecture = _detect_architecture(state_dict)
    backbone = _detect_backbone(state_dict)
    head = _detect_head(state_dict, architecture)
    spatial_dim = _detect_spatial_dim(state_dict)
    use_spatial = spatial_dim in (5, 12)
    use_shape = spatial_dim in (7, 12)
    print(f"Detected: arch={architecture}, backbone={backbone}, head={head}, "
          f"spatial_dim={spatial_dim}", file=sys.stderr)

    if architecture == "e2e":
        return _run_e2e(state_dict, args, device, backbone, head, spatial_dim,
                        use_spatial, use_shape)
    return _run_flat(state_dict, args, device, backbone, head)


def _format_per_prediction_block(c: int, cm: np.ndarray, pred_counts: np.ndarray,
                                 top_k: int) -> tuple[list[str], "dict | None"]:
    """Render one prediction class's block + return a fix-candidate dict if eligible."""
    cname = ALL_SUBTYPES[c]
    n_pred = int(pred_counts[c])
    if n_pred == 0:
        return [], None
    col = cm[:, c]
    precision = float(col[c]) / n_pred
    wrong_rate = 1.0 - precision
    order = np.argsort(col)[::-1][: top_k + 1]

    lines = ["-" * 78,
             f"Predicted: {cname:<25s}  n_predicted = {n_pred:>5d}  "
             f"precision = {precision:.3f}  (wrong = {wrong_rate*100:.1f}%)",
             "",
             f"  Actual GT distribution when model predicts '{cname}':"]
    alts = []
    for k in order:
        n_gt = int(col[k])
        if n_gt == 0:
            continue
        kname = ALL_SUBTYPES[int(k)]
        frac = n_gt / n_pred
        marker = "  ✓ correct" if k == c else ""
        lines.append(f"    {kname:<28s}  {n_gt:>5d}  ({frac*100:>5.1f}%){marker}")
        if k != c:
            alts.append((kname, n_gt, frac))

    sig = [(n, count, f) for (n, count, f) in alts if f >= 0.05]
    fix = None
    if sig and wrong_rate >= 0.20:
        target = [cname] + [n for (n, _, _) in sig]
        slug = cname.lower().replace('+', 'pos').replace('-', '').replace(' ', '_')
        lines += ["", f"  → fix_{slug}: discriminator among {target}"]
        fix = {"predicted": cname, "n_predicted": n_pred,
               "precision": precision, "fix_classes": target}
    lines.append("")
    return lines, fix


def _build_report(args, weights_path: Path, gt_flat: np.ndarray, pred_flat: np.ndarray) -> str:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for g, p in zip(gt_flat, pred_flat):
        cm[g, p] += 1
    pred_counts = cm.sum(axis=0)
    rank = np.argsort(pred_counts)[::-1]
    n_to_show = args.top_n_predicted if args.top_n_predicted is not None else N_CLASSES
    top_n = rank[:n_to_show]

    header_msg = (f"Showing all {N_CLASSES} subtypes (sorted by prediction count, desc):"
                  if args.top_n_predicted is None
                  else f"Showing the top-{args.top_n_predicted} most-frequently-predicted subtypes:")
    lines = [
        "=" * 78,
        f"Per-Prediction GT Distribution Analysis  ({args.split} split)",
        f"Weights: {weights_path}",
        f"Total samples: {len(gt_flat)}",
        "=" * 78, "", header_msg, "",
    ]
    fix_candidates = []
    for c in top_n:
        block, fix = _format_per_prediction_block(int(c), cm, pred_counts, args.top_k)
        lines.extend(block)
        if fix:
            fix_candidates.append(fix)

    lines += ["=" * 78,
              "Recommended fix-model candidates (sorted by impact = n_pred × wrong_rate):",
              "=" * 78]
    fix_candidates.sort(key=lambda d: d["n_predicted"] * (1 - d["precision"]), reverse=True)
    lines.append(f"{'Predicted':<25s}  {'n_pred':>6s}  {'prec':>6s}  {'impact':>6s}  fix classes")
    for fc in fix_candidates:
        impact = int(fc["n_predicted"] * (1 - fc["precision"]))
        cls_str = " | ".join(fc["fix_classes"])
        lines.append(f"{fc['predicted']:<25s}  {fc['n_predicted']:>6d}  "
                     f"{fc['precision']:>6.3f}  {impact:>6d}  {cls_str}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Per-prediction GT distribution analysis.")
    ap.add_argument("--weights", required=True,
                    help="Path to best_checkpoint.pt — or, for stagewise, the parent "
                         "directory holding l1_lineage/, l2_tumour/, l2_immune/, l2_stromal/.")
    ap.add_argument("--splits-dir", default=None,
                    help="Stagewise only: directory with train.csv/val.csv/test.csv. "
                         "Defaults to pipeline/stagewise/splits.")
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

    gt_flat, pred_flat = _dispatch_inference(weights_path, args, device)
    gt_flat = np.array(gt_flat, dtype=np.int64)
    pred_flat = np.array(pred_flat, dtype=np.int64)
    print(f"Total samples: {len(gt_flat)}", file=sys.stderr)

    report = _build_report(args, weights_path, gt_flat, pred_flat)
    print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nSaved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
