"""Gene-baseline training entry point (Plan B — Janesick Fig 4b-d).

Trains a small MLP on the gene-expression columns of Janesick et al.
2023 supplementary table `Fig. 4b-d` to predict the 13-class cell
label. Uses the same spatial-tile split *protocol* as flat / e2e /
stagewise (same fractions, seed, tile size), but applied to Fig 4b-d's
own (x_centroid, y_centroid) — see pipeline/gene_baseline/dataset.py
for why we cannot share byte-identical cells with the H&E pipelines.

Usage:
    # Headline experiment — 12-gene IHC-like marker subset
    python -m pipeline.gene_baseline.run_train \\
        --variant marker \\
        --epochs 30 --batch-size 256 --lr 1e-3 \\
        --output-dir saved_models/gene_baseline/marker

    # Sanity bound — all 33 Fig 4b-d genes
    python -m pipeline.gene_baseline.run_train \\
        --variant full \\
        --epochs 30 --batch-size 256 --lr 1e-3 \\
        --output-dir saved_models/gene_baseline/full

Hyperparameters (default, mirroring flat/stagewise where it matters):
  Optimizer        : AdamW
  LR / weight decay: 1e-3 / 1e-4
  Scheduler        : CosineAnnealingLR
  Loss             : CE with sqrt_inverse class weights, label smoothing 0.1
  Max epochs       : 30
  Patience         : 8
  Best by          : val macro F1

Outputs (under --output-dir):
  best_checkpoint.pt   (with metadata: variant, gene_names, class_names, history)
  last_checkpoint.pt
  training_log.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.gene_baseline.dataset import build_gene_loaders, IHC_MARKERS  # noqa: E402
from pipeline.gene_baseline.model import create_gene_model  # noqa: E402


# =====================================================================
# Defaults
# =====================================================================

DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LABEL_SMOOTHING = 0.1
DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_EPOCHS = 30
DEFAULT_PATIENCE = 8
DEFAULT_GRAD_CLIP = 1.0


# =====================================================================
# Train / eval
# =====================================================================

def _train_one_epoch(model, loader, optimizer, criterion, device, grad_clip=DEFAULT_GRAD_CLIP):
    model.train()
    total_loss, n_seen, n_correct = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
        n_correct += (logits.argmax(dim=1) == y).sum().item()
    return total_loss / max(1, n_seen), n_correct / max(1, n_seen)


def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            tgts.extend(y.cpu().tolist())
    macro_f1 = f1_score(tgts, preds, average="macro", zero_division=0)
    acc = accuracy_score(tgts, preds)
    return total_loss / max(1, n), acc, macro_f1


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a gene-only baseline classifier (full panel or 12-marker subset).")
    p.add_argument("--variant", choices=["marker", "full"], default="marker",
                   help="'marker' = 12 IHC-like genes (headline); "
                        "'full' = all 33 Fig 4b-d genes (sanity upper bound).")
    p.add_argument("--data-root", type=str, default=None,
                   help="Path to Data/. Defaults to pipeline.lib.config.DATA_ROOT")
    p.add_argument("--xenium-dir", type=str, default=None,
                   help="Folder with cell_feature_matrix.h5 + cells.csv.gz. "
                        "Defaults to <data_root>/xenium_rep1.")
    p.add_argument("--metadata-dir", type=str, default=None,
                   help="Folder with cbr.csv. Defaults to <data_root>/metadata_code.")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Where to save checkpoints + training_log.txt.")
    p.add_argument("--markers", nargs="+", default=None,
                   help="Override the marker list (only when --variant marker). "
                        "Default: pipeline.gene_baseline.dataset.IHC_MARKERS.")
    p.add_argument("--epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--label-smoothing", type=float, default=DEFAULT_LABEL_SMOOTHING)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42,
                   help="Same default as flat/e2e/stagewise so the spatial "
                        "split is byte-identical.")
    p.add_argument("--split-mode", choices=["spatial", "roi-holdout"],
                   default="spatial",
                   help="'spatial' = 70/15/15 spatial-tile split (default); "
                        "'roi-holdout' = hold one Janesick ROI out as test, "
                        "spatial-split rest into train/val. Used for "
                        "leave-one-ROI-out CV (run_roi_holdout.py).")
    p.add_argument("--test-roi", type=str, default=None,
                   help="ROI to hold out as test when --split-mode=roi-holdout. "
                        "One of: InvasiveA, DCIS1A, DCIS1B, DCIS1C, DCIS1D, "
                        "DCIS1E, DCIS2A, DCIS2B, DCIS2C.")
    return p.parse_args()


def _resolve_paths(args) -> dict:
    data_root = Path(args.data_root) if args.data_root else cfg.DATA_ROOT
    xenium_dir = (Path(args.xenium_dir) if args.xenium_dir
                  else data_root / "xenium_rep1")
    metadata_dir = (Path(args.metadata_dir) if args.metadata_dir
                    else data_root / "metadata_code")
    return {"data_root": data_root, "xenium_dir": xenium_dir, "metadata_dir": metadata_dir}


def _save_ckpt(path: Path, *, epoch: int, model, variant: str, gene_names,
                class_names, history, split_mode: str, test_roi: Optional[str],
                best_macro_f1=None):
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "architecture": "gene_baseline",
        "variant": variant,
        "gene_names": list(gene_names),
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "history": history,
        "split_mode": split_mode,
        "test_roi": test_roi,
    }
    if best_macro_f1 is not None:
        payload["best_macro_f1"] = best_macro_f1
    torch.save(payload, path)


def main():
    args = parse_args()

    # Reproducibility — same seed convention as the rest of the pipelines.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = _resolve_paths(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.txt"
    log_lines: List[str] = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"Device: {device}")
    log(f"Data root: {paths['data_root']}")
    log(f"Xenium dir: {paths['xenium_dir']}")
    log(f"Metadata dir: {paths['metadata_dir']}")
    log(f"Output: {output_dir}")
    log(f"Variant: {args.variant}")
    log(f"Split mode: {args.split_mode}"
        + (f"  test_roi={args.test_roi}" if args.split_mode == "roi-holdout" else ""))

    markers = tuple(args.markers) if args.markers else None

    bundle = build_gene_loaders(
        data_root=paths["data_root"],
        xenium_dir=paths["xenium_dir"],
        metadata_dir=paths["metadata_dir"],
        variant=args.variant,
        split_mode=args.split_mode,
        test_roi=args.test_roi,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        markers=markers,
    )
    train_loader = bundle["train_loader"]
    val_loader = bundle["val_loader"]
    n_genes = bundle["n_genes"]
    gene_names = bundle["gene_names"]
    class_weights = bundle["class_weights"].to(device)

    log(f"Genes:    {n_genes} ({gene_names if n_genes <= 20 else f'<{n_genes} genes>'})")
    log(f"Cells:    paired={bundle['paired_count']:,}  "
        f"train={len(bundle['train_idx']):,}  val={len(bundle['val_idx']):,}  "
        f"test={len(bundle['test_idx']):,}")
    log(f"Class weights (sqrt_inverse): "
        f"{class_weights.cpu().numpy().round(3).tolist()}")

    model = create_gene_model(n_genes=n_genes, num_classes=13, variant=args.variant).to(device)
    log(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    log(f"Hyperparameters: {{lr={args.lr}, weight_decay={args.weight_decay}, "
        f"batch={args.batch_size}, epochs={args.epochs}, patience={args.patience}, "
        f"label_smoothing={args.label_smoothing}}}")

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_one_epoch(model, train_loader, optimizer,
                                                 criterion, device)
        val_loss, val_acc, val_f1 = _evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        log(f"Epoch {epoch:>3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} macro_f1={val_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} | t={elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1,
        })

        _save_ckpt(output_dir / "last_checkpoint.pt",
                   epoch=epoch, model=model, variant=args.variant,
                   gene_names=gene_names, class_names=bundle["class_names"],
                   history=history,
                   split_mode=args.split_mode, test_roi=args.test_roi)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            _save_ckpt(output_dir / "best_checkpoint.pt",
                       epoch=epoch, model=model, variant=args.variant,
                       gene_names=gene_names, class_names=bundle["class_names"],
                       history=history, best_macro_f1=best_f1,
                       split_mode=args.split_mode, test_roi=args.test_roi)
            log(f"  ✓ new best macro_f1={best_f1:.4f}  → saved best_checkpoint.pt")
        else:
            no_improve += 1
            log(f"  no improvement ({no_improve}/{args.patience})  "
                f"best so far: {best_f1:.4f}@ep{best_epoch}")
            if no_improve >= args.patience:
                log(f"Early stopping at epoch {epoch}.")
                break

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone. Best val macro_f1 = {best_f1:.4f} (epoch {best_epoch})")
    log(f"Saved checkpoint: {output_dir / 'best_checkpoint.pt'}")

    (output_dir / "training_summary.json").write_text(
        json.dumps({"variant": args.variant, "best_macro_f1": best_f1,
                    "best_epoch": best_epoch, "n_genes": n_genes,
                    "paired_count": bundle["paired_count"],
                    "n_train": len(bundle["train_idx"]),
                    "n_val": len(bundle["val_idx"]),
                    "n_test": len(bundle["test_idx"])}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
