"""CLI entry point for training a fix model.

A fix model is a specialised classifier that runs after the e2e main
model when the main model predicts a low-precision class. See
pipeline/fix/configs.py for the available fix names and which classes
each fix discriminates among.

Usage (from project root):

    python -m pipeline.fix.run_train \
        --fix-name invasive_tumor \
        --backbone vit --epochs 25 --batch-size 128 --lr 2.83e-4 \
        --metadata-dir Data/metadata_code

    # or train all configured fix models in sequence:
    for fix in invasive_tumor t_cells dcis_2 dcis_1 myoepi_acta2; do
        python -m pipeline.fix.run_train --fix-name $fix --backbone vit \
            --epochs 25 --batch-size 128 --lr 2.83e-4 \
            --metadata-dir Data/metadata_code
    done
"""
import argparse
import math
import sys
import time
from pathlib import Path

# Make `pipeline` importable as a top-level package whether the script is run
# directly or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from torch.optim.lr_scheduler import LambdaLR  # noqa: E402

from pipeline.lib import config  # noqa: E402
from pipeline.fix.configs import get_config  # noqa: E402
from pipeline.fix.dataset import (  # noqa: E402
    build_fix_loaders,
    compute_inverse_sqrt_class_weights,
)
from pipeline.fix.model import create_fix_model  # noqa: E402


def _build_scheduler(optimizer, train_loader, epochs, warmup_ratio):
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _focal_ce(logits, targets, gamma=0.0, weight=None, label_smoothing=0.0):
    if gamma <= 0.0:
        return F.cross_entropy(logits, targets, weight=weight, label_smoothing=label_smoothing)
    ce = F.cross_entropy(logits, targets, weight=weight,
                         label_smoothing=label_smoothing, reduction='none')
    pt = torch.exp(-ce)
    return ((1.0 - pt) ** gamma * ce).mean()


def _evaluate(model, loader, device, class_weights=None, focal_gamma=0.0):
    model.eval()
    total_loss, n = 0.0, 0
    preds, tgts = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = _focal_ce(logits, labels, gamma=focal_gamma,
                             weight=class_weights)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            tgts.extend(labels.cpu().tolist())
    macro_f1 = f1_score(tgts, preds, average="macro", zero_division=0)
    acc = sum(p == t for p, t in zip(preds, tgts)) / max(1, len(preds))
    return {"loss": total_loss / max(1, n), "accuracy": acc, "macro_f1": macro_f1}


def parse_args():
    p = argparse.ArgumentParser(description="Train a fix model for cascade refinement.")
    p.add_argument("--fix-name", required=True,
                   help="Which fix model to train (see pipeline/fix/configs.py).")
    p.add_argument("--backbone", choices=["vit", "resnet"], default="vit")
    p.add_argument("--head", choices=["linear", "mlp"], default="linear")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.83e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--focal-gamma", type=float, default=0.0,
                   help="0.0 = plain CE; 2.0 is the standard long-tail value.")
    p.add_argument("--patience", type=int, default=10,
                   help="Epochs of no val macro_f1 improvement before early stop.")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--class-weights", choices=["none", "inverse-sqrt"], default="inverse-sqrt",
                   help="Default inverse-sqrt because fix tasks still have residual imbalance.")
    p.add_argument("--checkpoint-dir", type=str, default=None,
                   help="Default: saved_models/fix/<fix_name>_<backbone>/")
    return p.parse_args()


def main():
    args = parse_args()
    fix_cfg = get_config(args.fix_name)
    fix_classes = fix_cfg["fix_classes"]
    trigger = fix_cfg["trigger"]
    num_classes = len(fix_classes)

    print(f"\n=== Training fix model '{args.fix_name}' ===", flush=True)
    print(f"  Trigger:     {trigger}", flush=True)
    print(f"  Fix classes: {fix_classes}", flush=True)
    print(f"  Backbone:    {args.backbone} ({args.head} head)", flush=True)
    print(f"  Device:      {config.DEVICE}", flush=True)

    train_loader, val_loader, _test_loader, train_counts = build_fix_loaders(
        fix_classes,
        batch_size=args.batch_size,
        augment=not args.no_augment,
        split_mode=args.split_mode,
        spatial_tile_size=args.spatial_tile_size,
        metadata_dir=Path(args.metadata_dir) if args.metadata_dir else None,
    )

    class_weights = None
    if args.class_weights == "inverse-sqrt":
        class_weights = compute_inverse_sqrt_class_weights(train_counts, num_classes).to(config.DEVICE)
        print(f"  Class weights (inverse-sqrt): {class_weights.cpu().numpy().round(3).tolist()}",
              flush=True)

    model = create_fix_model(
        args.backbone,
        num_classes=num_classes,
        mlp_head=(args.head == "mlp"),
    ).to(config.DEVICE)

    # Differential LR: backbone gets a fraction; projection / classifier get full.
    param_groups = [
        {"params": model.backbone.parameters(),   "lr": args.lr * 0.1},
        {"params": model.projection.parameters(), "lr": args.lr * 0.5},
        {"params": model.classifier.parameters(), "lr": args.lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = _build_scheduler(optimizer, train_loader, args.epochs, args.warmup_ratio)

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else \
        (config.MODEL_ROOT / "fix" / f"{args.fix_name}_{args.backbone}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_checkpoint.pt"
    last_path = ckpt_dir / "last_checkpoint.pt"
    print(f"  Checkpoint dir: {ckpt_dir}", flush=True)

    best_f1 = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, n_seen, correct = 0.0, 0, 0
        for step, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = _focal_ce(logits, labels, gamma=args.focal_gamma,
                             weight=class_weights, label_smoothing=args.label_smoothing)
            loss.backward()
            if args.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            running += loss.item() * images.size(0)
            n_seen += images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"  ep{epoch} step {step}/{len(train_loader)} | "
                      f"loss={loss.item():.4f} acc={correct/max(1,n_seen):.4f} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)

        train_loss = running / max(1, n_seen)
        val_metrics = _evaluate(model, val_loader, config.DEVICE,
                                class_weights=class_weights, focal_gamma=args.focal_gamma)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
              f"val_macro_f1={val_metrics['macro_f1']:.4f} | time={elapsed:.1f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        # Save last
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(),
            "history": history, "best_f1": best_f1,
            "fix_name": args.fix_name, "fix_classes": fix_classes,
            "trigger": trigger, "backbone": args.backbone, "head": args.head,
        }, last_path)

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            no_improve = 0
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "history": history, "best_f1": best_f1,
                "fix_name": args.fix_name, "fix_classes": fix_classes,
                "trigger": trigger, "backbone": args.backbone, "head": args.head,
            }, best_path)
            print(f"  ✓ New best macro_f1={best_f1:.4f} → saved {best_path}", flush=True)
        else:
            no_improve += 1
            print(f"  No improvement {no_improve}/{args.patience} (best_f1={best_f1:.4f})",
                  flush=True)
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

    print(f"\n=== Done. Best val macro_f1 = {best_f1:.4f}  →  {best_path}", flush=True)


if __name__ == "__main__":
    main()
