"""Evaluate a trained cellgraph checkpoint on val/test.

Two modes mirror the trainer:
    --phase singlecell : evaluate SingleCellModel checkpoint
    --phase tilegraph  : evaluate CellGraphModel checkpoint

Outputs to --save-dir:
    evaluation_summary.txt    flat-13 macro F1, per-class F1, hier accuracy,
                              lineage-routing breakdown
    confusion_lineage.png     3×3 lineage confusion matrix
    confusion_subtype.png     13×13 flat subtype confusion matrix
    subtype_per_class.png     per-class precision/recall/F1 bars
    history.json (copied)     training history if present
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix as sk_confusion_matrix,
    f1_score, precision_recall_fscore_support, recall_score,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.lib import config
from pipeline.cellgraph.data.cell_dataset import build_singlecell_loaders
from pipeline.cellgraph.data.tile_graph_dataset import build_tilegraph_loaders
from pipeline.cellgraph.models.cellgraph_model import CellGraphModel, SingleCellModel
from pipeline.cellgraph.train.losses import flat_target_from_hierarchy
from pipeline.cellgraph.train.train_singlecell import amp_context, resolve_amp_dtype


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["singlecell", "tilegraph"], default="singlecell")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--use-ema", action="store_true",
                   help="Load EMA state dict if present in the checkpoint.")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--backbone", default="virchow2",
                   choices=["virchow2", "uni2", "uni"])
    p.add_argument("--pretrained-path", type=Path, default=None)
    p.add_argument("--in-channels", type=int, default=5)
    p.add_argument("--lora-blocks", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--graph-depth", type=int, default=4)
    p.add_argument("--graph-heads", type=int, default=8)
    p.add_argument("--max-cells-per-tile", type=int, default=96)
    p.add_argument("--graph-k", type=int, default=8)

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--metadata-dir", type=Path, default=None)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16",
                   help="Autocast dtype. Match training-time precision for closest "
                        "numerical reproduction; bf16 is safe across the board.")
    return p.parse_args()


def _flat_offsets_from_counts(counts):
    offsets = [0]
    for c in counts[:-1]:
        offsets.append(offsets[-1] + c)
    return offsets


def _flat_class_names():
    out = []
    for lin in config.LINEAGES:
        out.extend(config.SUBTYPE_MAP[lin])
    return out


# ------------------------------------------------------------
# Inference + plots
# ------------------------------------------------------------

@torch.no_grad()
def collect_predictions(model, loader, flat_offsets, device, phase: str, amp_dtype=None):
    import time
    model.eval()
    flat_t, flat_p = [], []
    lin_t, lin_p = [], []
    n_total = 0
    t0 = time.time()
    n_batches = len(loader)
    print(f"Running inference on {n_batches} batches "
          f"(amp={amp_dtype}) ...", flush=True)
    for batch_idx, batch in enumerate(loader, start=1):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if batch["lineage"].numel() == 0:
            continue
        with amp_context(amp_dtype):
            out = model(batch)
        flat = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
        flat_t.extend(flat.cpu().tolist())
        flat_p.extend(out["subtype_logits"].argmax(dim=-1).cpu().tolist())
        lin_t.extend(batch["lineage"].cpu().tolist())
        lin_p.extend(out["lineage_logits"].argmax(dim=-1).cpu().tolist())
        n_total += int(batch["lineage"].size(0))
        if batch_idx % 20 == 0 or batch_idx == n_batches:
            elapsed = time.time() - t0
            print(f"  eval batch {batch_idx}/{n_batches} | "
                  f"samples={n_total} | {n_total/max(elapsed,1e-6):.1f} samples/s | "
                  f"elapsed={elapsed:.1f}s", flush=True)
    return (np.asarray(flat_t), np.asarray(flat_p),
            np.asarray(lin_t), np.asarray(lin_p))


def write_summary(save_dir: Path, flat_t, flat_p, lin_t, lin_p, class_names, lineage_names):
    macro_f1 = f1_score(flat_t, flat_p, average="macro",
                        labels=list(range(len(class_names))), zero_division=0)
    per_class = precision_recall_fscore_support(
        flat_t, flat_p, labels=list(range(len(class_names))),
        average=None, zero_division=0,
    )
    p_pc, r_pc, f_pc, sup = per_class
    lineage_acc = float((lin_t == lin_p).mean()) if len(lin_t) else 0.0
    flat_acc = float((flat_t == flat_p).mean()) if len(flat_t) else 0.0

    # Hierarchical accuracy: lineage and flat both right, where flat-class
    # belonging to predicted lineage subset implies lineage is correct
    # already, so this == flat_acc here. Kept the field for parity with e2e.
    hier_acc = flat_acc

    # Lineage-level breakdown per ground-truth subtype.
    flat_to_lineage = []
    for lin in config.LINEAGES:
        for _ in config.SUBTYPE_MAP[lin]:
            flat_to_lineage.append(lin)

    # Per-subtype lineage prediction breakdown.
    breakdown_lines = []
    for fc in range(len(class_names)):
        mask = flat_t == fc
        if mask.sum() == 0:
            continue
        gt_lineage_name = flat_to_lineage[fc]
        gt_lin_idx = config.LINEAGE_TO_INDEX[gt_lineage_name]
        preds = lin_p[mask]
        n = int(mask.sum())
        dist = [(preds == k).sum() / n for k in range(len(lineage_names))]
        recall = dist[gt_lin_idx]
        dist_str = ", ".join(f"{lineage_names[k]}={dist[k]:.2f}"
                             for k in range(len(lineage_names)))
        breakdown_lines.append(
            f"  {gt_lineage_name}/{class_names[fc]:<25s} (n={n:>5d}) "
            f"-> recall={recall:.3f}  [{dist_str}]"
        )

    summary_path = save_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("Cellgraph evaluation\n")
        fp.write("====================\n\n")
        fp.write(f"Lineage acc: {lineage_acc:.4f}\n")
        fp.write(f"Flat (subtype) acc: {flat_acc:.4f}\n")
        fp.write(f"Hierarchical accuracy: {hier_acc:.4f}\n")
        fp.write(f"Subtype macro F1: {macro_f1:.4f}\n\n")
        fp.write("Per-class metrics:\n")
        for i, name in enumerate(class_names):
            fp.write(f"  {name:<25s} support={int(sup[i]):>5d}  P={p_pc[i]:.3f}  "
                     f"R={r_pc[i]:.3f}  F1={f_pc[i]:.3f}\n")
        fp.write("\nLineage-level recall per ground-truth subtype:\n")
        for line in breakdown_lines:
            fp.write(line + "\n")
    print(f"Saved {summary_path}", flush=True)
    return {
        "macro_f1": macro_f1, "lineage_acc": lineage_acc,
        "flat_acc": flat_acc, "hier_acc": hier_acc,
        "p_per_class": p_pc.tolist(), "r_per_class": r_pc.tolist(),
        "f_per_class": f_pc.tolist(), "support": sup.tolist(),
    }


def plot_confusion(targets, preds, names, title, out_path):
    cm = sk_confusion_matrix(targets, preds, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(max(5, len(names) * 0.7), max(4, len(names) * 0.6)))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)),
           xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_bars(metrics, names, out_path):
    p = metrics["p_per_class"]; r = metrics["r_per_class"]; f = metrics["f_per_class"]
    n = len(names)
    x = np.arange(n)
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(8, n * 0.95), 5))
    ax.bar(x - w, p, w, label="Precision")
    ax.bar(x,     r, w, label="Recall")
    ax.bar(x + w, f, w, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_title("Subtype per-class metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    args = parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | phase: {args.phase}", flush=True)

    if args.phase == "singlecell":
        loaders = build_singlecell_loaders(
            batch_size=args.batch_size,
            image_size=224,
            split_mode=args.split_mode,
            metadata_dir=args.metadata_dir,
            tile_size=args.tile_size,
            seed=args.seed,
            num_workers=args.num_workers,
            train_augment=False,
            stain_aug=False,
        )
        eval_loader = loaders["val"] if args.split == "val" else loaders["test"]
        model = SingleCellModel(
            backbone_name=args.backbone,
            pretrained_path=args.pretrained_path,
            in_channels=args.in_channels,
            morphology_dim=loaders["morphology_dim"],
            embed_dim=args.embed_dim,
            num_lineages=len(loaders["lineages"]),
            subtype_counts=loaders["subtype_counts"],
            lora_blocks=args.lora_blocks,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
        ).to(device)
    else:
        loaders = build_tilegraph_loaders(
            batch_size=args.batch_size,
            image_size=224,
            split_mode=args.split_mode,
            metadata_dir=args.metadata_dir,
            tile_size=args.tile_size,
            seed=args.seed,
            num_workers=args.num_workers,
            train_augment=False,
            stain_aug=False,
            max_cells_per_tile=args.max_cells_per_tile,
            graph_k=args.graph_k,
            edge_dropout=0.0,
        )
        eval_loader = loaders["val"] if args.split == "val" else loaders["test"]
        model = CellGraphModel(
            backbone_name=args.backbone,
            pretrained_path=args.pretrained_path,
            in_channels=args.in_channels,
            morphology_dim=loaders["morphology_dim"],
            embed_dim=args.embed_dim,
            num_lineages=len(loaders["lineages"]),
            subtype_counts=loaders["subtype_counts"],
            lora_blocks=args.lora_blocks,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            graph_depth=args.graph_depth,
            graph_heads=args.graph_heads,
            graph_edge_dim=8,
        ).to(device)

    # Load weights.
    payload = torch.load(args.weights, map_location=device)
    if args.use_ema and isinstance(payload, dict) and payload.get("ema_state"):
        sd = payload["ema_state"]
        print("Loading EMA weights.", flush=True)
    elif isinstance(payload, dict) and "model_state" in payload:
        sd = payload["model_state"]
    else:
        sd = payload
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"WARNING: {len(unexpected)} unexpected keys: {unexpected[:5]} ...", flush=True)
    print(f"Loaded weights: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    flat_offsets = _flat_offsets_from_counts(loaders["subtype_counts"])
    class_names = _flat_class_names()
    amp_dtype = resolve_amp_dtype(args.precision)
    flat_t, flat_p, lin_t, lin_p = collect_predictions(
        model, eval_loader, flat_offsets, device, phase=args.phase, amp_dtype=amp_dtype,
    )
    print(f"Collected {len(flat_t)} predictions on '{args.split}'", flush=True)

    metrics = write_summary(args.save_dir, flat_t, flat_p, lin_t, lin_p,
                            class_names=class_names, lineage_names=loaders["lineages"])
    plot_confusion(lin_t, lin_p, loaders["lineages"], "Lineage confusion",
                   args.save_dir / "confusion_lineage.png")
    plot_confusion(flat_t, flat_p, class_names, "Subtype confusion (flat 13)",
                   args.save_dir / "confusion_subtype.png")
    plot_per_class_bars(metrics, class_names, args.save_dir / "subtype_per_class.png")
    with (args.save_dir / "metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
