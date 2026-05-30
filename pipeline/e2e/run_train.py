import argparse
import math
import sys
from pathlib import Path

# Make `pipeline` importable as a top-level package whether the script is run
# directly (`python pipeline/e2e/run_train.py`) or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch  # noqa: E402
from pipeline.lib import config  # noqa: E402
from pipeline.lib.data_utils import build_loaders  # noqa: E402
from pipeline.e2e.models import create_model  # noqa: E402
from pipeline.e2e.train.train_end_to_end import train_model as train_end_to_end  # noqa: E402


# ------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------

def _parse_int_list(text: str):
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def parse_args():
    parser = argparse.ArgumentParser(description="Train hierarchical cell classifiers (end-to-end).")
    parser.add_argument("--model", choices=["vit", "mobilenet", "resnet", "foundation", "pixel"], default="resnet",
                        help="Backbone model to train. 'foundation' = pathology SSL encoder (UNI/Phikon/...) — "
                             "see models.foundation_loader for supported encoders. Requires --foundation-name "
                             "and --foundation-checkpoint. 'pixel' = no learned vision (flatten the image → "
                             "linear classifier). True baseline floor; size with --pixel-pool-size.")
    parser.add_argument("--pixel-pool-size", type=int, default=0,
                        help="Pixel model only. 0 = no pooling (full H*W*3 flatten); >0 = "
                             "AdaptiveAvgPool2d(pool_size) before flatten (e.g. 32 → 3*32*32=3072 features).")
    parser.add_argument("--foundation-name", choices=["uni", "phikon", "virchow2"], default=None,
                        help="Which foundation model to use when --model foundation. Loaders are in "
                             "models.foundation_loader.")
    parser.add_argument("--foundation-checkpoint", type=str, default=None,
                        help="Path to foundation model weights (downloaded separately via huggingface-cli).")
    parser.add_argument("--foundation-no-freeze", action="store_true",
                        help="Fine-tune the foundation backbone instead of using it as a frozen feature extractor. "
                             "Default: backbone is frozen (linear-probe-style fast training).")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE,
                        help="Input resolution (H=W) fed to the backbone. Default 224 matches "
                             "all pretrained backbones' native size. Use 448 with --model foundation "
                             "--foundation-name virchow2 to exploit ViT-H/14's 4× attention budget "
                             "(32×32=1024 tokens vs 16×16=256 at 224). Requires --batch-size halved "
                             "(VRAM scales quadratically with token count).")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for training and validation.")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS,
                        help="DataLoader workers per loader. Affects only data loading speed; "
                             "checkpoints are independent of this value. Bump to 8 on AutoDL.")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="Mixed-precision training. bf16 gives ~2x speedup on Ampere+ GPUs "
                             "without GradScaler; fp16 needs GradScaler. Checkpoint format is "
                             "unaffected: state_dict is always stored in fp32. Default keeps "
                             "fp32 to match historical Phikon E2E runs exactly.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of total steps used for warmup.")
    parser.add_argument("--grad-clip-norm", type=float, default=0.0, help="Gradient clipping max norm (0 disables clipping).")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing value for CE/Focal losses.")
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="Focal loss gamma (>0 enables focal loss, 0 keeps CE).")
    parser.add_argument("--hybrid", action="store_true", help="Include hybrid classes in training.")
    parser.add_argument("--resume", type=str, default=None, help="Path to resume checkpoint.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory to save checkpoints.")
    parser.add_argument("--output", type=str, default=None, help="Final model output path.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (epochs with no val loss improvement).")
    parser.add_argument("--best-criterion",
                        choices=["weighted_acc", "weighted_f1", "loss", "minority_f1", "hier_acc"],
                        default="weighted_f1",
                        help="Criterion for selecting best_checkpoint. "
                             "'hier_acc' uses true hierarchical accuracy (both lineage AND subtype "
                             "must be correct) — closest to deployment metric. "
                             "'minority_f1' adds min(prolif_f1, mac2_f1) floor to penalise collapse. "
                             "'weighted_acc' / 'weighted_f1' average lineage and subtype metrics. ")
    parser.add_argument("--best-lineage-weight", type=float, default=0.5,
                        help="Lineage weight in weighted best criterion.")
    parser.add_argument("--best-subtype-weight", type=float, default=0.5,
                        help="Subtype weight in weighted best criterion.")
    parser.add_argument("--best-minority-weight", type=float, default=0.3,
                        help="Weight for min(prolif_f1, mac2_f1) term in minority_f1 criterion.")
    parser.add_argument("--subtype-weight", type=float, default=1.0, help="Loss weight multiplier for subtype heads (>1 forces more subtype focus).")
    parser.add_argument("--flat-aux-weight", type=float, default=0.0,
                        help="Auxiliary 13-class flat-head loss weight. "
                             "0 disables the flat auxiliary objective; try 0.3-0.7 with --routing soft at evaluation.")
    parser.add_argument("--immune-weight", type=float, default=1.0, help="Class weight for Immune lineage in lineage loss (>1 penalises Immune misclassification more).")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentation (use only resize+normalize).")
    parser.add_argument("--use-spatial-features", action="store_true",
                        help="Enable spatial neighbor features (5-dim per cell from cbr.csv): "
                             "local density, kNN distances, neighborhood eccentricity. "
                             "Designed to capture Immune-clustering vs Stromal-elongation context.")
    parser.add_argument("--use-shape-features", action="store_true",
                        help="Enable per-cell morphology features (7-dim from cbr.csv vertices): "
                             "area, perimeter, circularity, eccentricity, major/minor axis, aspect ratio. "
                             "Direct signal for distinguishing round Immune nuclei from elongated Stromal nuclei. "
                             "Can be combined with --use-spatial-features (concatenated).")
    parser.add_argument("--aux-immune-stromal-weight", type=float, default=0.0,
                        help="Weight for the auxiliary Immune-vs-Stromal binary head loss. "
                             "0 disables this head entirely. Recommended: 0.3-0.5. "
                             "Trained with focal loss on samples where GT lineage in {Immune, Stromal}.")
    parser.add_argument("--aux-focal-gamma", type=float, default=2.0,
                        help="Focal-loss gamma applied only to the auxiliary Immune-vs-Stromal head. "
                             "Higher = focus more on hard-to-classify samples (e.g., Mac2 morphologically similar to Stromal).")
    parser.add_argument("--aux-fusion-threshold", type=float, default=0.0,
                        help="At inference, when main lineage head's |P(Immune) - P(Stromal)| < this threshold, "
                             "defer to the aux head. 0 disables fusion (aux head is auxiliary supervision only). "
                             "Recommended: 0.15-0.25 once aux head is trained.")
    # Plan H: parallel Tumour-vs-Stromal aux head — addresses Myoepi → Tumour misrouting
    parser.add_argument("--aux-tumour-stromal-weight", type=float, default=0.0,
                        help="Weight for the Plan H Tumour-vs-Stromal binary aux head loss. "
                             "0 disables this head entirely. Recommended: 0.3 (lower than Imm-Str's 0.5 — "
                             "Myoepi misrouting is less catastrophic than Mac2's). "
                             "Trained with focal loss on samples where GT lineage in {Tumour, Stromal}.")
    parser.add_argument("--aux-tumour-stromal-focal-gamma", type=float, default=2.0,
                        help="Focal-loss gamma for the Tumour-vs-Stromal aux head. "
                             "Higher = focus more on Myoepi-like cells that get confused with Tumour.")
    parser.add_argument("--aux-tumour-stromal-fusion-threshold", type=float, default=0.0,
                        help="At inference, when main head's |P(Tumour) - P(Stromal)| < this threshold, "
                             "defer to the Tumour-vs-Stromal aux head. Recommended: 0.20.")
    parser.add_argument("--no-extra-aug", action="store_true", help="Disable BOTH GaussianBlur AND ElasticTransform (legacy compatibility flag).")
    parser.add_argument("--no-gaussian-blur", action="store_true", help="Disable GaussianBlur only (keeps ElasticTransform if --no-extra-aug is also off).")
    parser.add_argument("--no-elastic-transform", action="store_true", help="Disable ElasticTransform only. Recommended: elastic deformation destroys nuclear shape (eccentricity, elongation) which is critical for distinguishing Stromal vs Immune cells.")
    parser.add_argument("--stain-aug", action="store_true",
                        help="Enable HED stain augmentation: perturbs H/E channel intensities in OD space "
                             "to simulate inter-batch / inter-scanner stain variability. Cheap and effective for "
                             "H&E robustness (much cheaper than full Macenko per-image normalization).")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of training set to use (e.g. 0.2 for quick ablation). Stratified by lineage.")
    parser.add_argument("--deferred-reweight-start", type=int, default=1,
                        help="Epoch to start applying class weights (deferred reweighting).")
    parser.add_argument("--deferred-reweight-ramp-epochs", type=int, default=0,
                        help="Ramp-up epochs from weight 1.0 to target weights after start epoch (0=step switch).")

    parser.add_argument("--multiscale-train", action="store_true",
                        help="Enable multi-scale training augmentation (for ablation).")
    parser.add_argument("--multiscale-sizes", type=str, default="192,224,256",
                        help="Comma-separated resize sizes used when --multiscale-train is enabled.")
    parser.add_argument("--crop-scale-min", type=float, default=0.8,
                        help="Min crop scale for RandomResizedCrop when multiscale is disabled.")
    parser.add_argument("--crop-scale-max", type=float, default=1.0,
                        help="Max crop scale for RandomResizedCrop when multiscale is disabled.")

    parser.add_argument("--dino-init", type=str, default=None,
                        help="Optional external ViT backbone checkpoint (e.g., DINO) for initialization.")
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
    parser.add_argument("--weight-t-cells",               type=float, default=1.0,
                        help="Class weight for T_Cells (merged CD4+ and CD8+ T cells).")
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
    parser.add_argument("--subtype-balanced-sampling",
                        choices=["off", "global", "within-lineage", "targeted"], default="off",
                        help="WeightedRandomSampler mode. "
                             "'off': shuffle=True (default). "
                             "'targeted': boost specific low-F1 classes via --sampler-boost-* flags "
                             "while preserving lineage proportions exactly — recommended. "
                             "'within-lineage': equalises all subtypes inside each lineage (proven to "
                             "hurt dominant classes). "
                             "'global': ablation only.")
    # Targeted sampler boosts: only (lin_idx, sub_idx) pairs with boost > 1.0 are upsampled.
    # Lineage proportions are always preserved — boosting Mac2 does NOT add more Immune batches overall.
    parser.add_argument("--sampler-boost-prolif",       type=float, default=1.0,
                        help="Targeted sampler boost for Prolif_Invasive_Tumor (Tumour, sub=1).")
    parser.add_argument("--sampler-boost-mac2",         type=float, default=1.0,
                        help="Targeted sampler boost for Macrophages_2 (Immune, sub=3).")
    parser.add_argument("--sampler-boost-periv",        type=float, default=1.0,
                        help="Targeted sampler boost for Perivascular-Like (Stromal, sub=3).")
    parser.add_argument("--sampler-boost-b-cells",      type=float, default=1.0,
                        help="Targeted sampler boost for B_Cells (Immune, sub=1).")
    parser.add_argument("--sampler-boost-endothelial",  type=float, default=1.0,
                        help="Targeted sampler boost for Endothelial (Stromal, sub=0).")
    parser.add_argument("--sampler-boost-macrophages1", type=float, default=1.0,
                        help="Targeted sampler boost for Macrophages_1 (Immune, sub=2).")
    parser.add_argument("--sq-inverse", action="store_true",
                        help="Auto-compute per-class weights as 1/sqrt(train_count) within each lineage head. "
                             "Overrides all manual --weight-* values.")
    parser.add_argument("--seed", type=int, default=3888,
                        help="Seed for torch / numpy RNGs (default 3888 to match stagewise).")
    # Step 4 — head style + projection depth
    parser.add_argument("--head-style", choices=["linear", "mlp"], default="linear",
                        help="Architecture for lineage / flat / aux heads. Subtype heads still use --head. "
                             "'linear' (default) preserves v6 behaviour; 'mlp' adds 1 hidden layer.")
    parser.add_argument("--projection-depth", type=int, default=1,
                        help="Depth of the shared projection (1 = legacy LN+Linear+GELU; 2 = +another Linear+GELU).")
    # Step 3 — K+1 OOD subtype class
    parser.add_argument("--subtype-ood-class", action="store_true",
                        help="Each subtype head outputs K+1 logits (extra 'not-this-lineage' class). "
                             "Off-lineage samples are labelled with the K+1 class. Breaks compat with v6 ckpts.")
    # Step 9 — per-lineage adapter (residual MLP per lineage before subtype head)
    parser.add_argument("--lineage-adapter-dim", type=int, default=0,
                        help="Hidden dim of the per-lineage residual adapter MLP. 0 = disabled. "
                             "Try 128-256. Distinct from --head-style mlp: this makes the FEATURES "
                             "lineage-conditional before they enter the subtype head; the adapter is "
                             "zero-initialised so initial behaviour matches no-adapter.")
    # Step 5 — spatial-only late fusion head
    parser.add_argument("--spatial-late-weight", type=float, default=0.0,
                        help="Loss weight for the spatial-only late-fusion head. >0 enables training; "
                             "needs --use-spatial-features (and/or --use-shape-features) to be set. "
                             "Eval blends via --spatial-blend-alpha.")
    # Step 1 — LoRA on foundation backbone
    parser.add_argument("--lora-blocks", type=int, default=0,
                        help="Foundation track only. Number of trailing transformer blocks to "
                             "wrap with LoRA. 0 = disabled (default).")
    parser.add_argument("--lora-rank", type=int, default=8,
                        help="LoRA rank when --lora-blocks > 0.")
    parser.add_argument("--lora-alpha", type=float, default=16.0,
                        help="LoRA scaling alpha when --lora-blocks > 0 (effective scale = alpha/rank).")
    # Step 7 — EMA
    parser.add_argument("--use-ema", action="store_true",
                        help="Maintain an exponential-moving-average copy of the model weights "
                             "during training; saved into best_checkpoint.pt as 'ema_state'. "
                             "At eval time, pass --use-ema to load the EMA state.")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="EMA decay (closer to 1 = slower averaging). Only used with --use-ema.")
    return parser.parse_args()


# ------------------------------------------------------------
# Backbone Initialization
# ------------------------------------------------------------

def _load_backbone_init_weights(model, ckpt_path: Path):
    """Best-effort load for external ViT pretraining checkpoints (including many DINO exports)."""
    payload = torch.load(ckpt_path, map_location="cpu")
    if isinstance(payload, dict):
        for key in ("teacher", "student", "model", "state_dict"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break

    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint format in {ckpt_path}")

    model_state = model.backbone.state_dict()
    loaded = {}
    for k, v in payload.items():
        key = k
        for prefix in ("module.", "backbone.", "encoder.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in model_state and model_state[key].shape == v.shape:
            loaded[key] = v

    missing, unexpected = model.backbone.load_state_dict(loaded, strict=False)
    print(
        f"Backbone init: loaded {len(loaded)} tensors from {ckpt_path} | missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )


# ------------------------------------------------------------
# DataLoader Builder
# ------------------------------------------------------------

def _build_targeted_boosts(args) -> dict:
    """Map CLI --sampler-boost-* flags to {(lin_idx, sub_idx): float} for the targeted sampler."""
    lin = config.LINEAGE_TO_INDEX
    sub = config.SUBTYPE_LOCAL_INDEX
    raw = {
        (lin["Tumour"], sub["Tumour"]["Prolif_Invasive_Tumor"]): args.sampler_boost_prolif,
        (lin["Immune"], sub["Immune"]["Macrophages_2"]):          args.sampler_boost_mac2,
        (lin["Stromal"], sub["Stromal"]["Perivascular-Like"]):    args.sampler_boost_periv,
        (lin["Immune"], sub["Immune"]["B_Cells"]):                args.sampler_boost_b_cells,
        (lin["Stromal"], sub["Stromal"]["Endothelial"]):          args.sampler_boost_endothelial,
        (lin["Immune"], sub["Immune"]["Macrophages_1"]):          args.sampler_boost_macrophages1,
    }
    return {k: v for k, v in raw.items() if v != 1.0}


def _build_loaders_from_args(args):
    return build_loaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        include_hybrid=args.hybrid,
        augment=not args.no_augment,
        extra_aug=not args.no_extra_aug,
        use_spatial_features=args.use_spatial_features,
        use_shape_features=args.use_shape_features,
        subset_fraction=args.subset,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
            "export_path":  Path(args.split_export) if args.split_export else None,
        },
        multiscale={
            "enabled":       args.multiscale_train,
            "sizes":         _parse_int_list(args.multiscale_sizes),
            "crop_scale_min": args.crop_scale_min,
            "crop_scale_max": args.crop_scale_max,
            "gaussian_blur":     not args.no_gaussian_blur,
            "elastic_transform": not args.no_elastic_transform,
            "stain_aug":         args.stain_aug,
        },
        sampler_options={
            "mode":          args.subtype_balanced_sampling,
            "target_boosts": _build_targeted_boosts(args),
        },
    )


# ------------------------------------------------------------
# Subtype Class Weights
# ------------------------------------------------------------

def _build_subtype_class_weights(args, per_class_counts=None):
    if args.sq_inverse and per_class_counts is not None:
        result = {}
        for lin_idx, lin_name in enumerate(config.LINEAGES):
            subtypes = config.SUBTYPE_MAP[lin_name]
            weights = [1.0 / math.sqrt(max(1, per_class_counts.get((lin_idx, sub_idx), 1)))
                       for sub_idx in range(len(subtypes))]
            print(f"  sq-inverse weights [{lin_name}]: "
                  + ", ".join(f"{s}={w:.4f}(n={per_class_counts.get((lin_idx, i), 0)})"
                              for i, (s, w) in enumerate(zip(subtypes, weights))),
                  flush=True)
            result[lin_idx] = weights
        return result
    
    per_subtype = {
        "Invasive_Tumor":        args.weight_invasive_tumor,
        "Prolif_Invasive_Tumor": args.weight_prolif_invasive_tumor,
        "DCIS_1":                args.weight_dcis_1,
        "DCIS_2":                args.weight_dcis_2,
        "T_Cells":               args.weight_t_cells,
        "B_Cells":               args.weight_b_cells,
        "Macrophages_1":         args.weight_macrophages_1,
        "Macrophages_2":         args.weight_macrophages_2,
        "Endothelial":           args.weight_endothelial,
        "Myoepi_ACTA2+":         args.weight_myoepi_acta2,
        "Myoepi_KRT15+":         args.weight_myoepi_krt15,
        "Perivascular-Like":     args.weight_perivascular_like,
        "Stromal":               args.weight_stromal,
    }
    return {
        lin_idx: [per_subtype[s] for s in config.SUBTYPE_MAP[lin_name]]
        for lin_idx, lin_name in enumerate(config.LINEAGES)
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    args = parse_args()
    import numpy as np
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"Starting training: model={args.model}, head={args.head}, epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, warmup_ratio={args.warmup_ratio}, hybrid={args.hybrid}, subtype_weight={args.subtype_weight}, flat_aux_weight={args.flat_aux_weight}, immune_weight={args.immune_weight}, seed={args.seed}", flush=True)
    print(f"Device: {config.DEVICE}", flush=True)

    train_loader, val_loader, test_loader, lineages, subtype_counts, per_class_counts = _build_loaders_from_args(args)
    print(
        f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, "
        f"Test batches: {len(test_loader)} (held out, not used during training)",
        flush=True,
    )
    print(f"Lineages: {lineages}", flush=True)

    from pipeline.lib.spatial_features import SPATIAL_FEATURE_DIM, SHAPE_FEATURE_DIM
    spatial_dim = (
        (SPATIAL_FEATURE_DIM if args.use_spatial_features else 0)
        + (SHAPE_FEATURE_DIM if args.use_shape_features else 0)
    )
    spatial_late_dim_arg = spatial_dim if (args.spatial_late_weight > 0.0 and spatial_dim > 0) else 0
    model = create_model(
        args.model,
        num_lineages=len(lineages),
        subtype_counts=subtype_counts,
        mlp_head=(args.head == "mlp"),
        spatial_dim=spatial_dim,
        foundation_name=args.foundation_name,
        foundation_checkpoint=args.foundation_checkpoint,
        foundation_freeze=not args.foundation_no_freeze,
        head_style=args.head_style,
        projection_depth=args.projection_depth,
        subtype_ood_class=args.subtype_ood_class,
        spatial_late_dim=spatial_late_dim_arg,
        lineage_adapter_dim=args.lineage_adapter_dim,
        image_size=args.image_size,
        pixel_pool_size=args.pixel_pool_size,
    )
    # Step 1 — LoRA on foundation backbone (no-op for vit/mobilenet/resnet).
    if args.lora_blocks > 0:
        if args.model != "foundation":
            print(f"WARNING: --lora-blocks {args.lora_blocks} ignored: LoRA is only wired up for "
                  f"--model foundation (this run is --model {args.model}).", flush=True)
        else:
            from pipeline.e2e.models.lora import apply_lora_to_foundation
            apply_lora_to_foundation(model, n_blocks=args.lora_blocks,
                                     rank=args.lora_rank, alpha=args.lora_alpha)
    if args.dino_init:
        if args.model != "vit":
            raise ValueError("--dino-init is only supported with --model vit")
        _load_backbone_init_weights(model, Path(args.dino_init))
    model = model.to(config.DEVICE)
    print(f"Model initialized: {args.model}, head={args.head}\n", flush=True)

    model, history = train_end_to_end(
        model,
        train_loader,
        val_loader,
        device=config.DEVICE,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else config.MODEL_ROOT,
        resume_path=Path(args.resume) if args.resume else None,
        subtype_counts=subtype_counts,
        patience=args.patience,
        subtype_weight=args.subtype_weight,
        flat_aux_weight=args.flat_aux_weight,
        lineage_weights=[1.0, args.immune_weight, 1.0],
        subtype_class_weights=_build_subtype_class_weights(args, per_class_counts),
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
        grad_clip_norm=args.grad_clip_norm,
        deferred_reweight_start=args.deferred_reweight_start,
        deferred_reweight_ramp_epochs=args.deferred_reweight_ramp_epochs,
        best_criterion=args.best_criterion,
        best_lineage_weight=args.best_lineage_weight,
        best_subtype_weight=args.best_subtype_weight,
        best_minority_weight=args.best_minority_weight,
        aux_immune_stromal_weight=args.aux_immune_stromal_weight,
        aux_focal_gamma=args.aux_focal_gamma,
        aux_fusion_threshold=args.aux_fusion_threshold,
        aux_tumour_stromal_weight=args.aux_tumour_stromal_weight,
        aux_tumour_stromal_focal_gamma=args.aux_tumour_stromal_focal_gamma,
        aux_tumour_stromal_fusion_threshold=args.aux_tumour_stromal_fusion_threshold,
        spatial_late_weight=args.spatial_late_weight,
        subtype_ood_class=args.subtype_ood_class,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        precision=args.precision,
    )

    print("Training completed. Saving final weights...", flush=True)
    output_path = Path(args.output) if args.output else config.MODEL_ROOT / f"{args.model}_hierarchical.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved final model weights to {output_path}", flush=True)

    import json
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else config.MODEL_ROOT
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_score = None
    if history:
        best_score = max(
            (h.get("lineage_acc", 0.0) + h.get("subtype_acc", 0.0)) / 2.0
            for h in history
        )
    summary = {
        "model": args.model,
        "head": args.head,
        "lineages": lineages,
        "subtype_counts": subtype_counts,
        "epochs_run": len(history),
        "best_val_metric": best_score,
        "args": vars(args),
    }
    with open(checkpoint_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(checkpoint_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=str)
    print(f"Saved train_summary.json + training_history.json to {checkpoint_dir}", flush=True)


if __name__ == "__main__":
    main()
