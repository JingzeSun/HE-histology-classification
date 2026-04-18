import argparse
from pathlib import Path

import torch
import config
from data_utils import build_loaders
from models import create_model
from train.train_end_to_end import train_model as train_end_to_end
import train.train_stagewise as train_stagewise


def parse_args():
    parser = argparse.ArgumentParser(description="Train hierarchical cell classifiers.")
    parser.add_argument("--model", choices=["vit", "mobilenet", "resnet"], default="resnet", help="Backbone model to train.")
    parser.add_argument("--type", type=int, choices=[0, 1], default=0, help="Training type: 0=stagewise, 1=end-to-end.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for training and validation.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of total steps used for warmup.")
    parser.add_argument("--hybrid", action="store_true", help="Include hybrid classes in training.")
    parser.add_argument("--resume", type=str, default=None, help="Path to resume checkpoint.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory to save checkpoints.")
    parser.add_argument("--output", type=str, default=None, help="Final model output path.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs with no val loss improvement).")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Starting training: type={args.type} ({'stagewise' if args.type == 0 else 'end-to-end'}), model={args.model}, epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, warmup_ratio={args.warmup_ratio}, hybrid={args.hybrid}", flush=True)
    print(f"Device: {config.DEVICE}", flush=True)

    if args.type == 0:
        # Stagewise training
        print("Using stagewise training approach...", flush=True)
        train_stagewise.train_stagewise(config.DEVICE, base_save_dir=str(config.MODEL_ROOT / "stagewise"), include_hybrid=args.hybrid)
        print("Stagewise training completed.")
        return

    # End-to-end training
    print("Using end-to-end training approach...", flush=True)
    train_loader, val_loader, lineages, subtype_counts = build_loaders(batch_size=args.batch_size, include_hybrid=args.hybrid)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}", flush=True)
    print(f"Lineages: {lineages}", flush=True)

    model = create_model(
        args.model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
    )
    model = model.to(config.DEVICE)
    print(f"Model initialized: {args.model}\n", flush=True)

    model, _ = train_end_to_end(
        model,
        train_loader,
        val_loader,
        device=config.DEVICE,
        epochs=args.epochs,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else config.MODEL_ROOT,
        resume_path=Path(args.resume) if args.resume else None,
        subtype_counts=subtype_counts,
        patience=args.patience,
    )

    print("Training completed. Saving final weights...", flush=True)
    output_path = Path(args.output) if args.output else config.MODEL_ROOT / f"{args.model}_hierarchical.pt"
    model_state = model.state_dict()
    if isinstance(model_state, dict):
        torch.save(model_state, output_path)
    else:
        torch.save(model.state_dict(), output_path)
    print(f"Saved final model weights to {output_path}", flush=True)


if __name__ == "__main__":
    main()
