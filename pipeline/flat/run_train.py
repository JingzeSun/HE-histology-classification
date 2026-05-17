"""CLI entry point for flat 13-class training.

Usage example (from project root):

    python -m pipeline.flat.run_train \\
        --model vit \\
        --epochs 30 --batch-size 128 --lr 2.83e-4 \\
        --split-mode spatial --metadata-dir Data/metadata_code \\
        --checkpoint-dir saved_models/flat/vit_b128 \\
        --output saved_models/flat/vit_b128/final_model.pt \\
        --class-weights inverse-sqrt
"""
import argparse
from pathlib import Path

import torch

from pipeline.flat import config
from pipeline.flat.data_utils import build_flat_loaders, compute_inverse_sqrt_class_weights
from pipeline.flat.models import create_flat_model
from pipeline.flat.train import train_flat
from pipeline.lib.input_transforms import AUGMENTATION_MODES, INPUT_MODES
from pipeline.lib.spatial_features import (
    build_combined_feature_lookup,
    build_spatial_feature_lookup,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train a flat 13-class cell classifier.")
    p.add_argument("--model", choices=["vit", "resnet"], default="vit",
                   help="Backbone for the flat classifier.")
    p.add_argument("--head", choices=["linear", "mlp"], default="linear")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--focal-gamma", type=float, default=0.0,
                   help="Focal-loss gamma. 0.0 = plain CE; 2.0 is the standard long-tail value.")
    p.add_argument("--patience", type=int, default=15,
                   help="Epochs of no val macro_f1 improvement before early stopping.")
    p.add_argument("--selection-metric", choices=["macro_f1", "accuracy"], default="macro_f1",
                   help="Validation metric used to save best_checkpoint.pt.")
    p.add_argument("--no-augment", action="store_true",
                   help="Disable training-time augmentation.")
    p.add_argument("--augmentation", choices=list(AUGMENTATION_MODES), default="flip_only",
                   help="Augmentation preset. Use flip_only for fair stagewise comparison.")
    p.add_argument("--input-mode", choices=list(INPUT_MODES), default="full")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--splits-dir", type=str, default=None,
                   help="Use existing stagewise split CSVs for exact flat-vs-stagewise comparison.")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--feature-set", choices=["none", "spatial", "spatial_shape"],
                   default="none",
                   help="Optional metadata branch. Use spatial to match C_spatial stagewise.")
    p.add_argument("--cbr-path", type=str, default="Data/metadata_code/cbr.csv")
    p.add_argument("--class-weights", choices=["none", "inverse-sqrt"], default="none",
                   help="'inverse-sqrt' uses 1/sqrt(count) per class to mitigate imbalance.")
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--output", type=str, default=None,
                   help="Path to dump the final epoch's state_dict.")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"Starting flat training: model={args.model}, head={args.head}, "
          f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}", flush=True)
    print(f"Device: {config.DEVICE}", flush=True)

    spatial_lookup = None
    spatial_dim = 0
    if args.feature_set != "none":
        if args.model != "resnet":
            raise ValueError("--feature-set is only supported for flat ResNet baseline.")
        cbr_path = Path(args.cbr_path)
        if args.feature_set == "spatial_shape":
            spatial_lookup = build_combined_feature_lookup(cbr_path)
        else:
            spatial_lookup = build_spatial_feature_lookup(cbr_path)
        spatial_dim = len(next(iter(spatial_lookup.values()))) if spatial_lookup else 0
        print(f"Metadata feature branch: {args.feature_set} ({spatial_dim} dims)", flush=True)

    train_loader, val_loader, test_loader, train_class_counts = build_flat_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=not args.no_augment,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
        splits_dir=args.splits_dir,
        spatial_lookup=spatial_lookup,
        spatial_dim=spatial_dim,
        augmentation=args.augmentation,
        input_mode=args.input_mode,
    )
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | "
        f"Test batches: {len(test_loader)} (held out)",
        flush=True,
    )

    print("Per-class training counts (flat label → count):", flush=True)
    for cls_idx, name in enumerate(config.FLAT_CLASS_NAMES):
        print(f"  [{cls_idx:>2}] {name:<25s}: {train_class_counts.get(cls_idx, 0):>5d}",
              flush=True)

    class_weights = None
    if args.class_weights == "inverse-sqrt":
        class_weights = compute_inverse_sqrt_class_weights(train_class_counts, config.FLAT_NUM_CLASSES)
        print(f"Inverse-sqrt class weights: {class_weights.numpy().round(3).tolist()}", flush=True)

    model = create_flat_model(
        args.model,
        num_classes=config.FLAT_NUM_CLASSES,
        mlp_head=(args.head == "mlp"),
        spatial_dim=spatial_dim,
    ).to(config.DEVICE)
    print(f"Model initialised: {args.model} ({args.head} head, {config.FLAT_NUM_CLASSES} classes, "
          f"spatial_dim={spatial_dim})\n",
          flush=True)

    model, _ = train_flat(
        model, train_loader, val_loader,
        device=config.DEVICE,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_clip_norm=args.grad_clip_norm,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights,
        focal_gamma=args.focal_gamma,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else config.MODEL_ROOT,
        patience=args.patience,
        selection_metric=args.selection_metric,
    )

    output_path = Path(args.output) if args.output else (config.MODEL_ROOT / f"flat_{args.model}.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved final flat model weights to {output_path}", flush=True)


if __name__ == "__main__":
    main()
