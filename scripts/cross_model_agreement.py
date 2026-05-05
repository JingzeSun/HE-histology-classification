"""Cross-model agreement analysis.

Runs N independently-trained models on the same val/test split, compares
their predictions cell by cell, and quantifies how much of the error is
**model-invariant** (= a lower bound on irreducible error of the H&E
classification task).

Each cell falls into one of four categories:
  * all_correct       — every model got it right
  * all_same_wrong    — every model picked the SAME wrong class
                        (= the cell looks unambiguously like that wrong class)
  * partial_agreement — some models right, some wrong
  * all_disagree_wrong — every model gave a different (and wrong) answer
                        (= the cell is fundamentally on a boundary)

Per-class **ambiguity rate** = (all_same_wrong + all_disagree_wrong) / n_class.

Outputs:
  - {output_dir}/agreement_summary.txt         (human-readable thesis-style report)
  - {output_dir}/agreement_per_class.csv       (one row per class, 4 columns)
  - {output_dir}/predictions_dump.npz          (saved arrays for downstream
                                                 spatial mapping by direction A)

Different architectures (flat / e2e / stagewise) can be mixed freely.
For stagewise, point --weights at the parent dir holding the 4 task
subdirs (or any single stagewise checkpoint — siblings auto-discovered).

Usage:
    python scripts/cross_model_agreement.py \
        --weights saved_models/flat/vit_b128_v2_weights/best_checkpoint.pt \
                  saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
                  saved_models/stagewise \
        --names   flat_v2 e2e_v4 stagewise \
        --split   test \
        --metadata-dir Data/metadata_code \
        --splits-dir pipeline/stagewise/splits \
        --output-dir results/findings/cross_model_agreement_test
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
N_CLASSES = len(ALL_SUBTYPES)
SUBTYPE_TO_FLAT = {name: i for i, name in enumerate(ALL_SUBTYPES)}

STAGEWISE_TASKS = ("l1_lineage", "l2_tumour", "l2_immune", "l2_stromal")
STAGEWISE_L2_BY_LINEAGE = {"Tumour": "l2_tumour", "Immune": "l2_immune", "Stromal": "l2_stromal"}


def _flat_label(lineage_idx: int, sub_local_idx: int) -> int:
    offset = sum(len(cfg.SUBTYPE_MAP[cfg.LINEAGES[i]]) for i in range(lineage_idx))
    return offset + sub_local_idx


def _detect_architecture(state_dict) -> str:
    for k in state_dict:
        if k.startswith("subtype_heads.") or k.startswith("lineage_head."):
            return "e2e"
    return "flat"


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
    for k in state_dict:
        if re.match(r"^classifier\.0\.weight$", k):
            return "mlp"
    return "linear"


# ---------- per-architecture inference helpers ----------

def _predict_e2e(weights_path: Path, args, device):
    """Returns (paths, gt_flat, pred_flat) — all aligned by row index."""
    payload = torch.load(weights_path, map_location=device)
    state_dict = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload

    backbone = _detect_backbone(state_dict)
    head = _detect_head(state_dict, "e2e")
    spatial_dim = _detect_spatial_dim(state_dict)
    use_spatial = spatial_dim in (5, 12)
    use_shape = spatial_dim in (7, 12)
    print(f"  e2e: backbone={backbone}, head={head}, spatial_dim={spatial_dim}", file=sys.stderr)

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
    paths = [s[0] for s in loader.dataset.samples]

    model = create_model(
        backbone, num_lineages=len(lineages), subtype_counts=subtype_counts,
        mlp_head=(head == "mlp"), spatial_dim=spatial_dim,
    ).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
    model.eval()

    gt_flat, pred_flat = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            images, spatial, lineage_lbl, sub_lbl_local = batch
            images = images.to(device)
            spatial = spatial.to(device)
            outputs = model(images, spatial=spatial)
            lineage_pred = outputs["lineage"].argmax(dim=1)
            for i in range(images.size(0)):
                lp = int(lineage_pred[i].item())
                sub_pred_local = int(outputs["subtype_logits"][f"lineage_{lp}"][i].argmax().item())
                pred_flat.append(_flat_label(lp, sub_pred_local))
                gt_flat.append(_flat_label(int(lineage_lbl[i].item()),
                                           int(sub_lbl_local[i].item())))
            if batch_idx % 25 == 0 or batch_idx == len(loader):
                print(f"    batch {batch_idx}/{len(loader)}  ({len(gt_flat)} done)",
                      file=sys.stderr)
    return paths, np.array(gt_flat, dtype=np.int64), np.array(pred_flat, dtype=np.int64)


def _predict_flat(weights_path: Path, args, device):
    """Returns (paths, gt_flat, pred_flat)."""
    payload = torch.load(weights_path, map_location=device)
    state_dict = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload

    backbone = _detect_backbone(state_dict)
    head = _detect_head(state_dict, "flat")
    print(f"  flat: backbone={backbone}, head={head}", file=sys.stderr)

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
    paths = [str(s[0]) for s in loader.dataset.samples]

    num_classes = getattr(flat_cfg, "FLAT_NUM_CLASSES", N_CLASSES)
    model = create_flat_model(backbone, num_classes=num_classes,
                              mlp_head=(head == "mlp")).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
    model.eval()

    gt_flat, pred_flat = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            images, labels = batch
            images = images.to(device)
            logits = model(images)
            pred_flat.extend(logits.argmax(dim=1).cpu().tolist())
            gt_flat.extend(labels.cpu().tolist())
            if batch_idx % 25 == 0 or batch_idx == len(loader):
                print(f"    batch {batch_idx}/{len(loader)}  ({len(gt_flat)} done)",
                      file=sys.stderr)
    return paths, np.array(gt_flat, dtype=np.int64), np.array(pred_flat, dtype=np.int64)


def _resolve_stagewise_dir(weights_path: Path) -> "Path | None":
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


def _predict_stagewise(stagewise_dir: Path, args, device):
    """Returns (paths, gt_flat, pred_flat) using L1→L2 chained inference."""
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
    paths = df["filepath"].tolist()
    print(f"  stagewise: {len(paths)} samples from {csv_path}", file=sys.stderr)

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
            l2_pred = {t: heads[t](images).argmax(dim=1).cpu().tolist()
                       for t in STAGEWISE_L2_BY_LINEAGE.values()}
            for i, lp in enumerate(l1_pred):
                l2_task = STAGEWISE_L2_BY_LINEAGE[l1_names[lp]]
                sub_name = head_class_names[l2_task][l2_pred[l2_task][i]]
                pred_flat.append(SUBTYPE_TO_FLAT[sub_name])
                gt_flat.append(int(gt_idx[i].item()))
            if batch_idx % 25 == 0 or batch_idx == len(loader):
                print(f"    batch {batch_idx}/{len(loader)}  ({len(gt_flat)} done)",
                      file=sys.stderr)
    return paths, np.array(gt_flat, dtype=np.int64), np.array(pred_flat, dtype=np.int64)


def _predict(weights_path: Path, args, device):
    """Auto-route to stagewise / e2e / flat helper. Returns (paths, gt, pred)."""
    stagewise_dir = _resolve_stagewise_dir(weights_path)
    if stagewise_dir is not None:
        print(f"  arch=stagewise (4 heads under {stagewise_dir})", file=sys.stderr)
        return _predict_stagewise(stagewise_dir, args, device)

    payload = torch.load(weights_path, map_location=device)
    state_dict = (payload["model_state"]
                  if isinstance(payload, dict) and "model_state" in payload else payload)
    architecture = _detect_architecture(state_dict)
    if architecture == "e2e":
        return _predict_e2e(weights_path, args, device)
    return _predict_flat(weights_path, args, device)


# ---------- agreement analysis ----------

def _categorise_row(gt: int, preds: np.ndarray) -> str:
    """Return one of: all_correct / all_same_wrong / partial / all_disagree_wrong."""
    correct = preds == gt
    if correct.all():
        return "all_correct"
    if correct.any():
        return "partial_agreement"
    # No model is correct.
    if (preds == preds[0]).all():
        return "all_same_wrong"
    return "all_disagree_wrong"


def parse_args():
    p = argparse.ArgumentParser(description="Cross-model agreement analysis.")
    p.add_argument("--weights", nargs="+", required=True,
                   help="Paths to N model checkpoints (>= 2). flat / e2e / stagewise can be "
                        "mixed freely; for stagewise pass the parent dir holding the 4 task "
                        "subdirs (e.g. saved_models/stagewise) or any single task checkpoint.")
    p.add_argument("--names", nargs="+", default=None,
                   help="Short labels for each model (default: derived from path).")
    p.add_argument("--splits-dir", default=None,
                   help="Stagewise only: directory with train.csv/val.csv/test.csv. "
                        "Defaults to pipeline/stagewise/splits.")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--metadata-dir", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output-dir", required=True,
                   help="Where to write reports and predictions_dump.npz.")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", file=sys.stderr)

    if len(args.weights) < 2:
        raise ValueError("Need at least 2 model checkpoints for agreement analysis.")

    if args.names is None:
        args.names = [(Path(w).name if Path(w).is_dir() else Path(w).parent.name)
                      for w in args.weights]
    if len(args.names) != len(args.weights):
        raise ValueError("--names count must match --weights count.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run each model.
    per_model = {}     # name -> (paths, gt, pred)
    for name, weights in zip(args.names, args.weights):
        print(f"\n=== Running {name}  ({weights}) ===", file=sys.stderr)
        per_model[name] = _predict(Path(weights), args, device)

    # Sanity-check that all models saw the same set of cells.
    #
    # Different loaders return path objects in incompatible formats:
    #   * e2e:       Path objects (PosixPath('/abs/.../cell_X_Y.png'))
    #   * flat:      str (already string-cast)
    #   * stagewise: str from CSV, possibly absolute, possibly relative
    # Intersecting raw paths therefore fails (Path('/x') != '/x'). Align
    # by parsed cell_id from the filename instead — the only stable key
    # across all three loaders.
    cell_id_re = re.compile(r"cell_(\d+)_")

    def _cell_id_of(p) -> "int | None":
        name = Path(str(p)).name
        m = cell_id_re.search(name)
        return int(m.group(1)) if m else None

    per_model_by_id = {}
    for name, (paths, gt, pred) in per_model.items():
        keyed = {}
        for i, p in enumerate(paths):
            cid = _cell_id_of(p)
            if cid is None:
                continue
            keyed[cid] = (str(p), int(gt[i]), int(pred[i]))
        per_model_by_id[name] = keyed
        print(f"  {name}: {len(keyed)} cells keyed by cell_id", file=sys.stderr)

    common_ids = sorted(set.intersection(*(set(d.keys()) for d in per_model_by_id.values())))
    if not common_ids:
        raise RuntimeError(
            "No common cell_ids across models — paths lack a 'cell_<N>_' pattern "
            "or the underlying splits really do differ. Check split & metadata-dir."
        )
    print(f"\nIntersection of cells across all {len(per_model)} models: {len(common_ids)}",
          file=sys.stderr)

    # Build aligned arrays, keyed by the intersection of cell_ids.
    n = len(common_ids)
    all_paths = [per_model_by_id[args.names[0]][cid][0] for cid in common_ids]
    gt_aligned = np.empty(n, dtype=np.int64)
    pred_aligned = np.empty((n, len(args.names)), dtype=np.int64)
    for m_idx, name in enumerate(args.names):
        keyed = per_model_by_id[name]
        for j, cid in enumerate(common_ids):
            _path_j, gt_ij, pred_ij = keyed[cid]
            pred_aligned[j, m_idx] = pred_ij
            if m_idx == 0:
                gt_aligned[j] = gt_ij
            else:
                # sanity: GT must agree across models for the same cell
                assert gt_ij == gt_aligned[j], (
                    f"GT mismatch for cell_{cid} between {args.names[0]} and {name}"
                )

    # Categorise every cell.
    categories = np.array([_categorise_row(gt_aligned[i], pred_aligned[i]) for i in range(n)])

    # ---------- aggregate counts ----------
    counts = {c: int((categories == c).sum()) for c in
              ["all_correct", "all_same_wrong", "partial_agreement", "all_disagree_wrong"]}
    total = n

    # ---------- per-class ambiguity ----------
    per_class_rows = []
    for c_idx, name in enumerate(ALL_SUBTYPES):
        mask = gt_aligned == c_idx
        n_c = int(mask.sum())
        if n_c == 0:
            continue
        sub_cat = categories[mask]
        n_correct = int((sub_cat == "all_correct").sum())
        n_same_wrong = int((sub_cat == "all_same_wrong").sum())
        n_partial = int((sub_cat == "partial_agreement").sum())
        n_disagree = int((sub_cat == "all_disagree_wrong").sum())
        # ambiguity rate = fraction of cells where NO model was correct.
        # If all_same_wrong is high → cell has a confident wrong answer (the model is being decisive but wrong)
        # If all_disagree_wrong is high → cell is on a boundary (no model can place it)
        ambiguity_rate = (n_same_wrong + n_disagree) / max(1, n_c)
        per_class_rows.append({
            "class": name,
            "n": n_c,
            "all_correct": n_correct,
            "all_same_wrong": n_same_wrong,
            "partial_agreement": n_partial,
            "all_disagree_wrong": n_disagree,
            "ambiguity_rate": ambiguity_rate,
        })

    # Write per-class CSV.
    csv_path = out_dir / "agreement_per_class.csv"
    with csv_path.open("w", encoding="utf-8") as fp:
        fp.write("class,n,all_correct,all_same_wrong,partial_agreement,all_disagree_wrong,ambiguity_rate\n")
        for row in per_class_rows:
            fp.write(f"{row['class']},{row['n']},{row['all_correct']},{row['all_same_wrong']},"
                     f"{row['partial_agreement']},{row['all_disagree_wrong']},{row['ambiguity_rate']:.4f}\n")
    print(f"Saved {csv_path}", file=sys.stderr)

    # ---------- text report ----------
    lines = []
    lines.append("=" * 78)
    lines.append(f"Cross-Model Agreement Analysis  ({args.split} split)")
    lines.append(f"Models: {args.names}")
    lines.append(f"Total samples: {total}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Aggregate categories:")
    for c, count in counts.items():
        pct = 100.0 * count / total
        lines.append(f"  {c:<22s}: {count:>6d}  ({pct:>5.2f} %)")
    lines.append("")

    irreducible = (counts["all_same_wrong"] + counts["all_disagree_wrong"]) / total
    irreducible_strict = counts["all_same_wrong"] / total
    lines.append(f"Irreducible error lower bound (loose, all_same_wrong + all_disagree_wrong):")
    lines.append(f"  {irreducible*100:.2f} % of cells are wrong on EVERY model — no architecture/loss tuning can fix.")
    lines.append("")
    lines.append(f"Irreducible error lower bound (strict, all_same_wrong only):")
    lines.append(f"  {irreducible_strict*100:.2f} % of cells are confidently mis-classed by ALL models to the SAME wrong class —")
    lines.append(f"  the H&E signal is actively misleading here, not just ambiguous.")
    lines.append("")
    lines.append("Per-class ambiguity (fraction of cells no model gets right):")
    lines.append(f"  {'class':<25s} {'n':>6s}  {'all_correct':>11s}  {'same_wrong':>11s}  {'disagree':>10s}  {'ambig_rate':>10s}")
    for row in sorted(per_class_rows, key=lambda r: -r["ambiguity_rate"]):
        lines.append(f"  {row['class']:<25s} {row['n']:>6d}  "
                     f"{row['all_correct']:>11d}  {row['all_same_wrong']:>11d}  "
                     f"{row['all_disagree_wrong']:>10d}  {row['ambiguity_rate']*100:>9.2f}%")
    lines.append("")
    lines.append("Reading guide:")
    lines.append("  - High ambig_rate + dominated by 'same_wrong' → cell type is consistently MIS-IDENTIFIED")
    lines.append("    as one specific other class (a structural visual confusion, see CONFUSION_CLUSTERS_FINDINGS.md)")
    lines.append("  - High ambig_rate + dominated by 'disagree' → cell type is on a fluid boundary and")
    lines.append("    different models settle on different wrong answers")
    lines.append("  - Low ambig_rate → at least one model finds the right answer; this class is in principle")
    lines.append("    learnable from H&E given the right architecture/loss")

    report = "\n".join(lines)
    print(report)
    txt_path = out_dir / "agreement_summary.txt"
    txt_path.write_text(report, encoding="utf-8")
    print(f"\nSaved {txt_path}", file=sys.stderr)

    # ---------- predictions dump ----------
    np.savez(
        out_dir / "predictions_dump.npz",
        paths=np.array(all_paths, dtype=object),
        gt=gt_aligned,
        preds=pred_aligned,
        model_names=np.array(args.names, dtype=object),
        categories=categories.astype("<U22"),
    )
    print(f"Saved {out_dir / 'predictions_dump.npz'}  (for direction-A spatial mapping)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
