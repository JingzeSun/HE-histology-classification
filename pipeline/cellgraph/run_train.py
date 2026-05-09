"""Entry point for the cellgraph trainer.

Phase routing:
    --phase singlecell  -> M2 trainer (train_singlecell)
    --phase tilegraph   -> M4/M5 trainer (filled in later)

Default M2 config (designed for a single 24G GPU):
    batch=32, epochs=25, lr=2e-4, focal_gamma=2.0, label_smoothing=0.05,
    LoRA(rank=16, alpha=32, blocks=4), morph 16-d, 5-channel input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Make pipeline.* importable when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.cellgraph.data.cell_dataset import build_singlecell_loaders
from pipeline.cellgraph.data.tile_graph_dataset import build_tilegraph_loaders
from pipeline.cellgraph.models.cellgraph_model import CellGraphModel, SingleCellModel
from pipeline.cellgraph.train.train_singlecell import train_singlecell
from pipeline.cellgraph.train.train_tilegraph import train_tilegraph
from pipeline.cellgraph.train.losses import (
    build_target_class_weight,
    parse_class_weight_string,
)
from pipeline.lib import config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["singlecell", "tilegraph"], default="singlecell")
    p.add_argument("--backbone", default="virchow2",
                   choices=["virchow2", "uni2", "uni"])
    p.add_argument("--pretrained-path", type=Path, default=None,
                   help="Local Virchow2/UNI2 weights directory (preferred). "
                        "If omitted, will download from HF hub.")
    p.add_argument("--download-pretrained", action="store_true",
                   help="If set and --pretrained-path is empty, fetch weights from HF hub.")
    p.add_argument("--in-channels", type=int, default=5,
                   help="3 RGB + 1 target mask + 1 neighbor mask.")
    p.add_argument("--lora-blocks", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--lineage-aux-weight", type=float, default=0.3)
    p.add_argument("--minority-weight", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=8,
                   help="Early-stopping patience: stop if val score does not improve "
                        "for this many consecutive epochs. Set to 0 to disable.")
    p.add_argument("--min-epochs", type=int, default=0,
                   help="Earliest epoch at which early-stopping may fire. "
                        "Defaults to (warmup + small floor) inside the trainer.")

    # Phikon-style explicit class weights + deferred reweight
    p.add_argument("--class-weight", type=str, default=None,
                   help="Explicit per-class subtype loss weights. Format: "
                        "'Macrophages_2=5.5,Prolif_Invasive_Tumor=5.0,...'. Names "
                        "must match config.SUBTYPE_MAP. Missing classes default to 1.0. "
                        "When set, replaces the class-balanced focal recipe.")
    p.add_argument("--deferred-reweight-start", type=int, default=1,
                   help="Epoch at which class-weight ramp begins. 1 = from epoch 1.")
    p.add_argument("--deferred-reweight-ramp-epochs", type=int, default=0,
                   help="How many epochs to ramp from uniform (1.0) to target weights. "
                        "0 = step change at deferred_reweight_start.")

    # Phikon-style targeted sampler boosts
    p.add_argument("--sampler-boost-mac2",         type=float, default=1.0)
    p.add_argument("--sampler-boost-b-cells",      type=float, default=1.0)
    p.add_argument("--sampler-boost-mac1",         type=float, default=1.0)
    p.add_argument("--sampler-boost-prolif",       type=float, default=1.0)
    p.add_argument("--sampler-boost-periv",        type=float, default=1.0)
    p.add_argument("--sampler-boost-endothelial",  type=float, default=1.0)
    p.add_argument("--sampler-boost-myoepi-krt15", type=float, default=1.0)

    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--metadata-dir", type=Path, default=None)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--no-train-augment", action="store_true")
    p.add_argument("--no-stain-aug", action="store_true")
    p.add_argument("--neighbor-radius", type=float, default=80.0)
    p.add_argument("--subset-fraction", type=float, default=1.0,
                   help="Use a stratified subset of training cells (debug).")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--checkpoint-dir", type=Path,
                   default=Path("saved_models/cellgraph_m2"))
    p.add_argument("--resume", type=Path, default=None,
                   help="Path to last_checkpoint.pt to resume from. If omitted but "
                        "<checkpoint-dir>/last_checkpoint.pt exists, it is used "
                        "automatically. Pass --no-auto-resume to start over.")
    p.add_argument("--no-auto-resume", action="store_true",
                   help="Disable the auto-resume convenience: start fresh even when "
                        "<checkpoint-dir>/last_checkpoint.pt exists.")
    p.add_argument("--log-every", type=int, default=25)

    # tilegraph (M5) specific
    p.add_argument("--max-cells-per-tile", type=int, default=96)
    p.add_argument("--graph-k", type=int, default=8)
    p.add_argument("--graph-depth", type=int, default=4)
    p.add_argument("--graph-heads", type=int, default=8)
    p.add_argument("--edge-dropout", type=float, default=0.1)
    p.add_argument("--ssl-mask-ratio", type=float, default=0.20)
    p.add_argument("--ssl-weight", type=float, default=0.5)
    p.add_argument("--ssl-warmup-epochs", type=int, default=3)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--no-ema", action="store_true")

    # Mixed precision + torch.compile
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16",
                   help="Autocast dtype. bf16 (default) gives ~2x speedup on Ampere+ "
                        "without GradScaler. fp16 needs GradScaler. fp32 = legacy.")
    p.add_argument("--no-compile", action="store_true",
                   help="Disable torch.compile. Compile gives ~1.3x extra speedup on top "
                        "of bf16 but adds ~30-60s startup time.")
    p.add_argument("--compile-mode", default="reduce-overhead",
                   choices=["default", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode. reduce-overhead is the sweet spot.")
    return p.parse_args()


def _flat_offsets_from_counts(subtype_counts):
    offsets = [0]
    for c in subtype_counts[:-1]:
        offsets.append(offsets[-1] + c)
    return offsets


def _flat_class_names_in_order():
    out = []
    for lin in config.LINEAGES:
        out.extend(config.SUBTYPE_MAP[lin])
    return out


def _build_sampler_boosts(args) -> dict:
    raw = {
        "Macrophages_2":          args.sampler_boost_mac2,
        "B_Cells":                args.sampler_boost_b_cells,
        "Macrophages_1":          args.sampler_boost_mac1,
        "Prolif_Invasive_Tumor":  args.sampler_boost_prolif,
        "Perivascular-Like":      args.sampler_boost_periv,
        "Endothelial":            args.sampler_boost_endothelial,
        "Myoepi_KRT15+":          args.sampler_boost_myoepi_krt15,
    }
    return {k: v for k, v in raw.items() if abs(v - 1.0) > 1e-6}


def _resolve_resume(args) -> Path | None:
    if args.resume is not None:
        return args.resume
    if args.no_auto_resume:
        return None
    auto = args.checkpoint_dir / "last_checkpoint.pt"
    if auto.exists():
        print(f"[auto-resume] found {auto}; will resume. "
              f"Use --no-auto-resume to start fresh.", flush=True)
        return auto
    return None


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | phase: {args.phase} | num-workers: {args.num_workers}",
          flush=True)
    resume_path = _resolve_resume(args)

    # Resolve target class weights once (used in both phases).
    flat_class_names = _flat_class_names_in_order()
    cw_map = parse_class_weight_string(args.class_weight)
    target_class_weight = build_target_class_weight(cw_map, flat_class_names) if cw_map else None
    if target_class_weight is not None:
        nonone = {n: float(target_class_weight[i])
                  for i, n in enumerate(flat_class_names)
                  if abs(float(target_class_weight[i]) - 1.0) > 1e-6}
        print(f"[run_train] target class weights: {nonone}", flush=True)
    sampler_boosts = _build_sampler_boosts(args)
    if sampler_boosts:
        print(f"[run_train] sampler boosts: {sampler_boosts}", flush=True)

    if args.phase == "singlecell":
        print("Building single-cell dataset / loaders ...", flush=True)
        loaders = build_singlecell_loaders(
            batch_size=args.batch_size,
            image_size=224,
            split_mode=args.split_mode,
            metadata_dir=args.metadata_dir,
            tile_size=args.tile_size,
            seed=args.seed,
            num_workers=args.num_workers,
            train_augment=not args.no_train_augment,
            stain_aug=not args.no_stain_aug,
            neighbor_radius=args.neighbor_radius,
            subset_fraction=args.subset_fraction,
            sampler_boosts=sampler_boosts,
        )
        subtype_counts = loaders["subtype_counts"]
        flat_offsets = _flat_offsets_from_counts(subtype_counts)

        model = SingleCellModel(
            backbone_name=args.backbone,
            pretrained_path=args.pretrained_path,
            download_pretrained=args.download_pretrained,
            in_channels=args.in_channels,
            morphology_dim=loaders["morphology_dim"],
            embed_dim=args.embed_dim,
            num_lineages=len(loaders["lineages"]),
            subtype_counts=subtype_counts,
            lora_blocks=args.lora_blocks,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            dropout=args.dropout,
        ).to(device)

        train_singlecell(
            model, loaders,
            flat_offsets=flat_offsets,
            device=device,
            epochs=args.epochs,
            lr_base=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            grad_clip=args.grad_clip,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            lineage_aux_weight=args.lineage_aux_weight,
            minority_weight=args.minority_weight,
            patience=args.patience,
            min_epochs=args.min_epochs,
            target_class_weight=target_class_weight,
            deferred_reweight_start=args.deferred_reweight_start,
            deferred_reweight_ramp_epochs=args.deferred_reweight_ramp_epochs,
            precision=args.precision,
            use_compile=not args.no_compile,
            compile_mode=args.compile_mode,
            checkpoint_dir=args.checkpoint_dir,
            resume_path=resume_path,
            log_every=args.log_every,
        )
    else:
        # tilegraph phase
        print("Building tile-graph dataset / loaders ...", flush=True)
        loaders = build_tilegraph_loaders(
            batch_size=args.batch_size,
            image_size=224,
            split_mode=args.split_mode,
            metadata_dir=args.metadata_dir,
            tile_size=args.tile_size,
            seed=args.seed,
            num_workers=args.num_workers,
            train_augment=not args.no_train_augment,
            stain_aug=not args.no_stain_aug,
            neighbor_radius=args.neighbor_radius,
            max_cells_per_tile=args.max_cells_per_tile,
            graph_k=args.graph_k,
            edge_dropout=args.edge_dropout,
            subset_fraction=args.subset_fraction,
        )
        subtype_counts = loaders["subtype_counts"]
        flat_offsets = _flat_offsets_from_counts(subtype_counts)

        model = CellGraphModel(
            backbone_name=args.backbone,
            pretrained_path=args.pretrained_path,
            download_pretrained=args.download_pretrained,
            in_channels=args.in_channels,
            morphology_dim=loaders["morphology_dim"],
            embed_dim=args.embed_dim,
            num_lineages=len(loaders["lineages"]),
            subtype_counts=subtype_counts,
            lora_blocks=args.lora_blocks,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            graph_depth=args.graph_depth,
            graph_heads=args.graph_heads,
            graph_edge_dim=8,
            dropout=args.dropout,
        ).to(device)

        train_tilegraph(
            model, loaders,
            flat_offsets=flat_offsets,
            device=device,
            epochs=args.epochs,
            lr_base=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            grad_clip=args.grad_clip,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            lineage_aux_weight=args.lineage_aux_weight,
            minority_weight=args.minority_weight,
            patience=args.patience,
            min_epochs=args.min_epochs,
            target_class_weight=target_class_weight,
            deferred_reweight_start=args.deferred_reweight_start,
            deferred_reweight_ramp_epochs=args.deferred_reweight_ramp_epochs,
            precision=args.precision,
            use_compile=not args.no_compile,
            compile_mode=args.compile_mode,
            ssl_mask_ratio=args.ssl_mask_ratio,
            ssl_weight=args.ssl_weight,
            ssl_warmup_epochs=args.ssl_warmup_epochs,
            ema_decay=args.ema_decay,
            use_ema=not args.no_ema,
            checkpoint_dir=args.checkpoint_dir,
            resume_path=resume_path,
            log_every=args.log_every,
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
