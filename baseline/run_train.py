import argparse
from pathlib import Path

import torch
import config
from data_utils import build_loaders
from models import create_model
from train.train_end_to_end import train_model as train_end_to_end


def parse_args():
    parser = argparse.ArgumentParser(description="Train hierarchical cell classifiers (end-to-end).")
    parser.add_argument("--model", choices=["vit", "mobilenet", "resnet"], default="resnet", help="Backbone model to train.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for training and validation.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of total steps used for warmup.")
    parser.add_argument("--hybrid", action="store_true", help="Include hybrid classes in training.")
    parser.add_argument("--resume", type=str, default=None, help="Path to resume checkpoint.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory to save checkpoints.")
    parser.add_argument("--output", type=str, default=None, help="Final model output path.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (epochs with no val loss improvement).")
    parser.add_argument("--subtype-weight", type=float, default=1.0, help="Loss weight multiplier for subtype heads (>1 forces more subtype focus).")
    parser.add_argument("--immune-weight", type=float, default=1.0, help="Class weight for Immune lineage in lineage loss (>1 penalises Immune misclassification more).")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentation (use only resize+normalize).")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of training set to use (e.g. 0.2 for quick ablation). Stratified by lineage.")
    parser.add_argument("--split-mode", choices=["spatial", "random"], default="spatial",
                        help="Train/val split mode. 'spatial' reduces leakage by grouping nearby cells using metadata coordinates.")
    parser.add_argument("--spatial-tile-size", type=int, default=1024,
                        help="Tile size (in coordinate units) used for spatial grouping when --split-mode spatial.")
    parser.add_argument("--metadata-dir", type=str, default=None,
                        help="Path to metadata folder containing cbr.csv (defaults to Data/metadata_code).")
    parser.add_argument("--split-export", type=str, default=None,
                        help="Optional CSV path to export the resolved train/val split manifest.")
    # Per-subtype class weights (applied inside each lineage head's cross-entropy loss)
    parser.add_argument("--weight-invasive-tumor",        type=float, default=1.0, help="Class weight for Invasive_Tumor.")
    parser.add_argument("--weight-prolif-invasive-tumor", type=float, default=1.0, help="Class weight for Prolif_Invasive_Tumor.")
    parser.add_argument("--weight-dcis-1",                type=float, default=1.0, help="Class weight for DCIS_1.")
    parser.add_argument("--weight-dcis-2",                type=float, default=1.0, help="Class weight for DCIS_2.")
    parser.add_argument("--weight-cd4-t-cells",           type=float, default=1.0, help="Class weight for CD4+_T_Cells.")
    parser.add_argument("--weight-cd8-t-cells",           type=float, default=1.0, help="Class weight for CD8+_T_Cells.")
    parser.add_argument("--weight-b-cells",               type=float, default=1.0, help="Class weight for B_Cells.")
    parser.add_argument("--weight-macrophages-1",         type=float, default=1.0, help="Class weight for Macrophages_1.")
    parser.add_argument("--weight-macrophages-2",         type=float, default=1.0, help="Class weight for Macrophages_2.")
    parser.add_argument("--weight-endothelial",           type=float, default=1.0, help="Class weight for Endothelial.")
    parser.add_argument("--weight-myoepi-acta2",          type=float, default=1.0, help="Class weight for Myoepi_ACTA2+.")
    parser.add_argument("--weight-myoepi-krt15",          type=float, default=1.0, help="Class weight for Myoepi_KRT15+.")
    parser.add_argument("--weight-perivascular-like",     type=float, default=1.0, help="Class weight for Perivascular-Like.")
    parser.add_argument("--weight-stromal",               type=float, default=1.0, help="Class weight for Stromal.")
    parser.add_argument("--head", choices=["linear", "mlp"], default="linear",
                        help="Subtype head architecture. 'linear' = single Linear layer (default). "
                             "'mlp' = deep MLP with GELU+Dropout (dim->512->256->num_classes).")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Starting training: model={args.model}, head={args.head}, epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, warmup_ratio={args.warmup_ratio}, hybrid={args.hybrid}, subtype_weight={args.subtype_weight}, immune_weight={args.immune_weight}", flush=True)
    print(f"Device: {config.DEVICE}", flush=True)

    train_loader, val_loader, lineages, subtype_counts = build_loaders(
        batch_size=args.batch_size,
        include_hybrid=args.hybrid,
        augment=not args.no_augment,
        subset_fraction=args.subset,
        split_mode=args.split_mode,
        spatial_tile_size=args.spatial_tile_size,
        metadata_dir=Path(args.metadata_dir) if args.metadata_dir else None,
        split_export_path=Path(args.split_export) if args.split_export else None,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}", flush=True)
    print(f"Lineages: {lineages}", flush=True)

    model = create_model(
        args.model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(args.head == "mlp"),
    )
    model = model.to(config.DEVICE)
    print(f"Model initialized: {args.model}, head={args.head}\n", flush=True)

    # Build lineage_weights: [Tumour, Immune, Stromal]
    lineage_weights = [1.0, args.immune_weight, 1.0]

    # Build per-subtype class weights grouped by lineage index
    subtype_weight_values = {
        "Invasive_Tumor":        args.weight_invasive_tumor,
        "Prolif_Invasive_Tumor": args.weight_prolif_invasive_tumor,
        "DCIS_1":                args.weight_dcis_1,
        "DCIS_2":                args.weight_dcis_2,
        "CD4+_T_Cells":          args.weight_cd4_t_cells,
        "CD8+_T_Cells":          args.weight_cd8_t_cells,
        "B_Cells":               args.weight_b_cells,
        "Macrophages_1":         args.weight_macrophages_1,
        "Macrophages_2":         args.weight_macrophages_2,
        "Endothelial":           args.weight_endothelial,
        "Myoepi_ACTA2+":         args.weight_myoepi_acta2,
        "Myoepi_KRT15+":         args.weight_myoepi_krt15,
        "Perivascular-Like":     args.weight_perivascular_like,
        "Stromal":               args.weight_stromal,
    }
    subtype_class_weights = {
        lin_idx: [subtype_weight_values[s] for s in config.SUBTYPE_MAP[lin_name]]
        for lin_idx, lin_name in enumerate(config.LINEAGES)
    }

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
        subtype_weight=args.subtype_weight,
        lineage_weights=lineage_weights,
        subtype_class_weights=subtype_class_weights,
    )

    print("Training completed. Saving final weights...", flush=True)
    output_path = Path(args.output) if args.output else config.MODEL_ROOT / f"{args.model}_hierarchical.pt"
    torch.save(model.state_dict(), output_path)
    print(f"Saved final model weights to {output_path}", flush=True)


if __name__ == "__main__":
    main()
