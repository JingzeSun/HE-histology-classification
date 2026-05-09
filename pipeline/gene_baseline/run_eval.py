"""Gene-baseline evaluation entry point.

Produces an `evaluation_summary.txt` plus the key plots in the SAME format
as `pipeline/e2e/run_evaluation.py` and `pipeline/stagewise/e2e_test.py`,
so that `scripts/compare_pipelines.py` can ingest gene-baseline outputs
alongside flat / e2e / stagewise outputs without any special-casing.

The model produces flat 13-class logits. To populate the lineage- and
hierarchical-metric sections, we max-pool the flat logits within each
lineage group (so lineage_pred = lineage(flat_argmax) — consistent and
matches what pipeline.flat.run_evaluation does).

Usage:
    python -m pipeline.gene_baseline.run_eval \\
        --weights saved_models/gene_baseline/marker/best_checkpoint.pt \\
        --split test \\
        --save-dir results/gene_baseline/marker/test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix as sk_confusion_matrix  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.evaluation.metrics import (  # noqa: E402
    compute_lineage_metrics,
    compute_subtype_metrics,
    expected_calibration_error,
    hierarchical_accuracy_result,
    top_k_accuracy,
)
from pipeline.lib.evaluation.visualization import (  # noqa: E402
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from pipeline.gene_baseline.dataset import (  # noqa: E402
    ALL_SUBTYPES,
    SUBTYPE_TO_LINEAGE_IDX,
    SUBTYPE_TO_LOCAL_IDX,
    build_gene_loaders,
)
from pipeline.gene_baseline.model import GeneMLP  # noqa: E402


# =====================================================================
# Flat → (lineage, subtype) adapter
# =====================================================================

def _flat_to_lineage_idx() -> np.ndarray:
    """arr[flat_idx] = lineage_idx for that subtype (cfg.LINEAGES order)."""
    return np.array([SUBTYPE_TO_LINEAGE_IDX[s] for s in ALL_SUBTYPES], dtype=np.int64)


def _flat_to_local_idx() -> np.ndarray:
    """arr[flat_idx] = within-lineage subtype index (cfg.SUBTYPE_MAP order)."""
    return np.array([SUBTYPE_TO_LOCAL_IDX[s] for s in ALL_SUBTYPES], dtype=np.int64)


def _flat_logits_to_hierarchy(flat_logits: np.ndarray):
    """Aggregate flat 13-class logits into (lineage_logits (n,3),
    subtype_logits_per_sample) by max-pool within each lineage group.

    Returns:
      lineage_logits           : (n, 3) — col i = max over flat logits in
                                 cfg.LINEAGES[i]'s subtypes
      subtype_logits_per_sample: list[dict] keyed by `lineage_<idx>` with
                                 logits over that lineage's subtypes
                                 (cfg.SUBTYPE_MAP[lin] order)
    """
    n = flat_logits.shape[0]
    flat_to_lin = _flat_to_lineage_idx()
    n_lineages = len(cfg.LINEAGES)
    lineage_logits = np.full((n, n_lineages), -np.inf, dtype=np.float32)
    for lin_idx in range(n_lineages):
        cols = np.where(flat_to_lin == lin_idx)[0]
        lineage_logits[:, lin_idx] = flat_logits[:, cols].max(axis=1)

    # Per-lineage subtype slice for each sample.
    lin_to_cols: Dict[int, np.ndarray] = {
        lin_idx: np.array(
            [j for j, s in enumerate(ALL_SUBTYPES)
             if SUBTYPE_TO_LINEAGE_IDX[s] == lin_idx],
            dtype=np.int64,
        )
        for lin_idx in range(n_lineages)
    }
    # Order columns within each lineage by cfg.SUBTYPE_MAP[lineage].
    for lin_idx, lin in enumerate(cfg.LINEAGES):
        cols = lin_to_cols[lin_idx]
        # cols are flat indices in ALL_SUBTYPES order; reorder to cfg.SUBTYPE_MAP[lin] order.
        cfg_subs = cfg.SUBTYPE_MAP[lin]
        # Within the lineage, ALL_SUBTYPES order already follows cfg.SUBTYPE_MAP order
        # (because ALL_SUBTYPES was built as `[s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]`),
        # so the existing `cols` ordering is already correct.
        assert [ALL_SUBTYPES[j] for j in cols] == list(cfg_subs)
        lin_to_cols[lin_idx] = cols

    subtype_logits_per_sample: List[Dict[str, np.ndarray]] = []
    for i in range(n):
        row = {f"lineage_{lin_idx}": flat_logits[i, lin_to_cols[lin_idx]]
               for lin_idx in range(n_lineages)}
        subtype_logits_per_sample.append(row)

    return lineage_logits, subtype_logits_per_sample


# =====================================================================
# Inference
# =====================================================================

def _run_inference(model, loader, device) -> "tuple[np.ndarray, np.ndarray]":
    """Returns (flat_logits, flat_targets)."""
    model.eval()
    logits_chunks, target_chunks = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x).cpu().numpy()
            logits_chunks.append(logits)
            target_chunks.append(np.asarray(y))
    return np.concatenate(logits_chunks, axis=0), np.concatenate(target_chunks, axis=0)


def _flat_targets_to_hierarchy(flat_targets: np.ndarray):
    """Convert flat-13 targets into (lineage_targets, subtype_targets_local)."""
    flat_to_lin = _flat_to_lineage_idx()
    flat_to_loc = _flat_to_local_idx()
    return flat_to_lin[flat_targets], flat_to_loc[flat_targets]


# =====================================================================
# Plots
# =====================================================================

def _plot_subtype_per_class(metrics, save_path: Path, title="Gene baseline — Subtype Per-Class"):
    n = len(metrics["f1_per_class"])
    cls = ALL_SUBTYPES[:n]
    x = np.arange(n)
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(9, n * 1.4), 5))
    ax.bar(x - w, metrics["precision_per_class"], w, label="Precision", color="#42A5F5")
    ax.bar(x, metrics["recall_per_class"], w, label="Recall", color="#66BB6A")
    ax.bar(x + w, metrics["f1_per_class"], w, label="F1", color="#FFA726")
    ax.set_xticks(x)
    ax.set_xticklabels(cls, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(metrics["support_per_class"]):
        ax.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform())
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_metrics_summary(metrics: dict, save_path: Path, title_suffix: str = ""):
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                  color="#42A5F5", alpha=0.85, width=0.6, edgecolor="white")
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(f"Gene Baseline Evaluation Metrics Summary{title_suffix}")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_lineage_subtype_confusion(lineage_targets, subtype_targets, subtype_logits_ps,
                                         save_dir: Path):
    for lin_idx, lin_name in enumerate(cfg.LINEAGES):
        sub_classes = cfg.SUBTYPE_MAP[lin_name]
        n_sub = len(sub_classes)
        mask = lineage_targets == lin_idx
        if mask.sum() == 0:
            continue
        tgt_local = subtype_targets[mask]
        prd_local = np.array([
            int(np.argmax(subtype_logits_ps[i][f"lineage_{lin_idx}"]))
            for i in np.where(mask)[0]
        ])
        cm = sk_confusion_matrix(tgt_local, prd_local, labels=list(range(n_sub)))
        fig, ax = plt.subplots(figsize=(max(5, n_sub * 1.4), max(4, n_sub * 1.2)))
        im = ax.imshow(cm, cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(n_sub), yticks=np.arange(n_sub),
               xticklabels=sub_classes, yticklabels=sub_classes,
               ylabel="True", xlabel="Predicted",
               title=f"{lin_name} subtype confusion (gene baseline)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=9)
        plt.tight_layout()
        fname = save_dir / f"confusion_subtype_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gene-baseline Step 3: evaluation matching flat/e2e/stagewise output.")
    p.add_argument("--weights", required=True, help="Path to best_checkpoint.pt.")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--save-dir", required=True,
                   help="Where to write evaluation_summary.txt + plots.")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--xenium-dir", type=str, default=None)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-mode", choices=["spatial", "roi-holdout", "auto"],
                   default="auto",
                   help="'auto' (default) reads split_mode from the checkpoint "
                        "metadata. Pass 'spatial' or 'roi-holdout' to override.")
    p.add_argument("--test-roi", type=str, default=None,
                   help="Override the test_roi stored in the checkpoint "
                        "(only used when --split-mode resolves to roi-holdout).")
    return p.parse_args()


def _resolve_paths(args) -> dict:
    data_root = Path(args.data_root) if args.data_root else cfg.DATA_ROOT
    xenium_dir = (Path(args.xenium_dir) if args.xenium_dir
                  else data_root / "xenium_rep1")
    metadata_dir = (Path(args.metadata_dir) if args.metadata_dir
                    else data_root / "metadata_code")
    return {"data_root": data_root, "xenium_dir": xenium_dir, "metadata_dir": metadata_dir}


def _load_checkpoint(weights_path: Path, device) -> dict:
    payload = torch.load(weights_path, map_location=device)
    if not isinstance(payload, dict) or payload.get("architecture") != "gene_baseline":
        raise RuntimeError(f"{weights_path} is not a gene_baseline checkpoint.")
    return payload


def _build_metrics_summary(lineage_metrics, subtype_metrics, hierarchical, ece) -> dict:
    return {
        "Lineage\nMacro F1": lineage_metrics["macro_f1"],
        "Lineage\nBalanced Acc": lineage_metrics["balanced_accuracy"],
        "Lineage\nTop-2 Acc": lineage_metrics["top2_accuracy"],
        "Subtype\nMacro F1": subtype_metrics["macro_f1"],
        "Hierarchical\nAccuracy": hierarchical["hierarchical_accuracy"],
        "Lineage\nAcc": hierarchical["lineage_acc"],
        "Subtype\nAcc": hierarchical["subtype_acc"],
        "ECE": ece,
    }


def _write_summary(summary_path: Path, args, payload, n_eval, lineage_metrics,
                   subtype_metrics, hierarchical, ece, top2,
                   breakdown_lines: List[str]):
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write(f"Gene-baseline evaluation ({args.split} split)\n")
        fp.write(f"weights: {args.weights}\n")
        fp.write(f"variant: {payload.get('variant', '?')}\n")
        fp.write(f"n_genes: {len(payload.get('gene_names', []))}\n")
        fp.write(f"n_eval:  {n_eval}\n\n")

        fp.write("Lineage metrics:\n")
        for k, v in lineage_metrics.items():
            if k in ("confusion_matrix", "predictions"):
                continue
            fp.write(f"{k}: {v}\n")
        fp.write(f"top2_accuracy: {top2}\n")

        fp.write("\nSubtype metrics:\n")
        for k, v in subtype_metrics.items():
            if k == "predictions":
                continue
            fp.write(f"{k}: {v}\n")

        fp.write("\nHierarchical metrics:\n")
        for k, v in hierarchical.items():
            fp.write(f"{k}: {v}\n")

        fp.write(f"\nECE: {ece}\n")
        for line in breakdown_lines:
            fp.write(line + "\n")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint metadata first.
    payload = _load_checkpoint(Path(args.weights), device)
    variant = payload.get("variant", "marker")
    gene_names = payload.get("gene_names", [])
    n_genes = len(gene_names)
    print(f"Loaded checkpoint: variant={variant}, n_genes={n_genes}, "
          f"epoch={payload.get('epoch', '?')}, "
          f"best_macro_f1={payload.get('best_macro_f1', float('nan')):.4f}",
          flush=True)

    # Resolve split_mode and test_roi: CLI overrides checkpoint, else fall back
    # to the values saved in the checkpoint, else default to "spatial".
    if args.split_mode == "auto":
        split_mode = payload.get("split_mode", "spatial")
    else:
        split_mode = args.split_mode
    test_roi = args.test_roi if args.test_roi is not None else payload.get("test_roi")
    print(f"Split mode: {split_mode}"
          + (f"  test_roi={test_roi}" if split_mode == "roi-holdout" else ""),
          flush=True)

    # Rebuild loaders with the SAME genes/markers and split as training.
    paths = _resolve_paths(args)
    bundle = build_gene_loaders(
        data_root=paths["data_root"],
        xenium_dir=paths["xenium_dir"],
        metadata_dir=paths["metadata_dir"],
        variant=variant,
        split_mode=split_mode,
        test_roi=test_roi,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        markers=tuple(gene_names) if variant == "marker" else None,
    )
    if bundle["gene_names"] != gene_names:
        raise RuntimeError(f"Checkpoint gene order {gene_names} != "
                           f"freshly-built order {bundle['gene_names']}.")

    loader = bundle["val_loader"] if args.split == "val" else bundle["test_loader"]
    print(f"Eval split: {args.split}  ({len(loader.dataset)} cells)", flush=True)

    # Rebuild model, load weights.
    model = GeneMLP(n_genes=n_genes, num_classes=13,
                    hidden_dims=(64, 32) if variant == "marker" else (256, 128),
                    dropout=0.2 if variant == "marker" else 0.3).to(device)
    model.load_state_dict(payload["model_state"])

    # Inference + flat→hierarchy adapter.
    flat_logits, flat_targets = _run_inference(model, loader, device)
    lineage_logits, subtype_logits_ps = _flat_logits_to_hierarchy(flat_logits)
    lineage_targets, subtype_targets = _flat_targets_to_hierarchy(flat_targets)

    # Metrics (same helpers used by stagewise/e2e).
    lineage_metrics = compute_lineage_metrics(lineage_logits, lineage_targets)
    subtype_metrics = compute_subtype_metrics(subtype_logits_ps, lineage_logits,
                                               lineage_targets, subtype_targets)
    hierarchical = hierarchical_accuracy_result(lineage_logits, lineage_targets,
                                                 subtype_logits_ps, subtype_targets)
    ece = expected_calibration_error(lineage_logits, lineage_targets)
    top2 = top_k_accuracy(lineage_logits, lineage_targets, k=2)
    lineage_metrics["top2_accuracy"] = top2

    print("\nResults:")
    print(f"  Lineage macro F1       : {lineage_metrics['macro_f1']:.4f}")
    print(f"  Lineage balanced acc   : {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"  Lineage top-2 acc      : {top2:.4f}")
    print(f"  Subtype macro F1       : {subtype_metrics['macro_f1']:.4f}")
    print(f"  Hierarchical accuracy  : {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"  Lineage acc            : {hierarchical['lineage_acc']:.4f}")
    print(f"  Subtype acc            : {hierarchical['subtype_acc']:.4f}")
    print(f"  ECE                    : {ece:.4f}")

    # Plots.
    fig = plot_confusion_matrix(lineage_targets, lineage_metrics["predictions"],
                                 cfg.LINEAGES, title="Lineage confusion (gene baseline)")
    fig.savefig(save_dir / "confusion_lineage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_dir / 'confusion_lineage.png'}")

    _plot_per_lineage_subtype_confusion(lineage_targets, subtype_targets,
                                          subtype_logits_ps, save_dir)
    print("Saved confusion_subtype_<lineage>.png × 3")

    fig = plot_reliability_diagram(lineage_logits, lineage_targets)
    fig.savefig(save_dir / "reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved reliability_diagram.png")

    metrics_summary = _build_metrics_summary(lineage_metrics, subtype_metrics, hierarchical, ece)
    _plot_metrics_summary(metrics_summary, save_dir / "metrics_summary.png",
                           title_suffix=f" — {variant}")
    print("Saved metrics_summary.png")

    _plot_subtype_per_class(subtype_metrics, save_dir / "subtype_per_class.png",
                              title=f"Gene Baseline ({variant}) — Subtype Per-Class")
    print("Saved subtype_per_class.png")

    # Lineage breakdown — same format as stagewise/e2e for downstream parsing.
    breakdown_lines = ["", "Lineage-level recall per subtype:"]
    for lin_idx, lin_name in enumerate(cfg.LINEAGES):
        sub_classes = cfg.SUBTYPE_MAP[lin_name]
        for sub_idx, sub_name in enumerate(sub_classes):
            mask = (lineage_targets == lin_idx) & (subtype_targets == sub_idx)
            n = int(mask.sum())
            if n == 0:
                continue
            preds_for_these = lineage_metrics["predictions"][mask]
            dist = [float((preds_for_these == k).sum()) / n for k in range(len(cfg.LINEAGES))]
            dist_str = ", ".join(f"{cfg.LINEAGES[k]}={dist[k]:.2f}"
                                  for k in range(len(cfg.LINEAGES)))
            line = (f"  {lin_name}/{sub_name:<25s} (n={n:>5d}) -> "
                    f"recall={dist[lin_idx]:.3f}  [{dist_str}]")
            print(line)
            breakdown_lines.append(line)

    summary_path = save_dir / "evaluation_summary.txt"
    _write_summary(summary_path, args, payload, len(flat_targets),
                   lineage_metrics, subtype_metrics, hierarchical, ece, top2,
                   breakdown_lines)
    print(f"\nSaved {summary_path}")
    print(f"Done — all files in {save_dir}")


if __name__ == "__main__":
    main()
