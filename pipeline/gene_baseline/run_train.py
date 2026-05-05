"""(SKELETON — TO BE IMPLEMENTED)

CLI entry point for training a gene-baseline / multimodal classifier.

Usage (planned):
    # Headline experiment — 12-gene IHC-like subset
    python -m pipeline.gene_baseline.run_train \
        --variant marker \
        --epochs 30 --batch-size 256 --lr 1e-3 \
        --output-dir saved_models/gene_baseline/marker

    # Upper bound — full panel
    python -m pipeline.gene_baseline.run_train \
        --variant full \
        --epochs 30 --batch-size 256 --lr 1e-3 \
        --output-dir saved_models/gene_baseline/full

    # Multimodal fusion (uses e2e v4 backbone)
    python -m pipeline.gene_baseline.run_train \
        --variant multimodal \
        --vit-weights saved_models/e2e/vit_b128_v4_aux/best_checkpoint.pt \
        --epochs 30 --batch-size 64 --lr 5e-5 \
        --output-dir saved_models/gene_baseline/multimodal

Plan:
  - Reuse pipeline.lib.data_utils._split_indices_spatial for the same
    train/val/test partition as flat / e2e models (this is the keystone
    of fair comparison).
  - Train a simple MLP (variants 'full' and 'marker').
  - For 'multimodal', freeze the ViT backbone (loaded from --vit-weights)
    and train only the fusion head.
  - Evaluate on val (with --best-criterion macro_f1) and dump test
    metrics to results/findings/gene_baseline/<variant>/evaluation_summary.txt
    in the same format as flat / e2e evaluation summaries so they're
    directly comparable.

TODO:
  - argparse with --variant, --epochs, --batch-size, --lr, --weight-decay,
    --label-smoothing, --output-dir, --vit-weights, --markers
  - main() that dispatches to the variant
  - reuse the train_flat-style loop (loss=CE with class weights, AdamW,
    cosine LR, early stop on val macro_f1)
"""
# import argparse, sys
# from pathlib import Path
#
# _PROJECT_ROOT = Path(__file__).resolve().parents[2]
# if str(_PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(_PROJECT_ROOT))
#
# from pipeline.gene_baseline.dataset import build_gene_loaders
# from pipeline.gene_baseline.model import GeneMLP, MarkerSubsetMLP, MultimodalFusion


# def parse_args():
#     ...


# def main():
#     args = parse_args()
#     ...
