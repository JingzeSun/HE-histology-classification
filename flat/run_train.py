"""CLI entry point for flat 14-class training.

Usage example (from project root):

    python flat/run_train.py \\
        --model vit \\
        --epochs 30 --batch-size 128 --lr 2.83e-4 \\
        --split-mode spatial --metadata-dir Data/metadata_code \\
        --checkpoint-dir saved_models/flat/vit_b128 \\
        --output saved_models/flat/vit_b128/final_model.pt \\
        --class-weights inverse-sqrt
"""
import argparse
import sys
from pathlib import Path

# Make flat/ importable and ensure the project root is on sys.path so that
# pipeline.lib.* package imports resolve from inside flat/config.py and
# flat/data_utils.py. flat/ must take precedence so `import config` finds
# flat/config.py (which loads pipeline.lib.config + adds flat encoding).
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
_p = str(_PROJECT_ROOT)
if _p not in sys.path:
    sys.path.insert(0, _p)
_h = str(_HERE)
# Always remove any stale entry first, then re-insert at front to guarantee precedence.
sys.path = [p for p in sys.path if Path(p).resolve() != _HERE]
sys.path.insert(0, _h)

import torch  # noqa: E402

import config  # noqa: E402  (flat/config.py)
from data_utils import build_flat_loaders, compute_inverse_sqrt_class_weights  # noqa: E402
from models import create_flat_model  # noqa: E402
from train import train_flat  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train a flat 14-class cell classifier.")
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
    p.add_argument("--no-augment", action="store_true",
                   help="Disable training-time augmentation.")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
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

    train_loader, val_loader, test_loader, train_class_counts = build_flat_loaders(
        batch_size=args.batch_size,
        augment=not args.no_augment,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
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
    ).to(config.DEVICE)
    print(f"Model initialised: {args.model} ({args.head} head, {config.FLAT_NUM_CLASSES} classes)\n",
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
    )

    output_path = Path(args.output) if args.output else (config.MODEL_ROOT / f"flat_{args.model}.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved final flat model weights to {output_path}", flush=True)


if __name__ == "__main__":
    main()
