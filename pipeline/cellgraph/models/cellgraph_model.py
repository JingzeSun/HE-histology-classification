"""End-to-end model: encoder + ROI pool + (optional) graph + heads.

Two architecture variants share this file:

    - SingleCellModel:   M2 baseline (no graph). Per-cell forward only.
                         Used to validate "Virchow2 + mask + morph" gives
                         the predicted +5-7pp over Phikon-LoRA before the
                         graph reasoning layer is added.

    - CellGraphModel:    M4 full architecture (encoder + graph transformer
                         + heads). Implemented later in this file.

Both expose a forward(batch) that takes the dict-of-tensors emitted by
SingleCellDataset / TileGraphDataset and returns
    {"subtype_logits": (N, total_subtypes), "lineage_logits": (N, num_lineages)}
plus aux outputs.

`total_subtypes` is the sum of per-lineage subtype counts (4 + 4 + 5 = 13).
The model emits a flat 13-class head; the lineage head is auxiliary and
only used for the lineage-aux loss.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn

from pipeline.cellgraph.models.encoder import CellEncoder
from pipeline.cellgraph.models.roi_pool import CellEmbeddingHead, MaskedTokenPool


def _flat_offsets(subtype_counts: Sequence[int]):
    offsets = [0]
    for c in subtype_counts[:-1]:
        offsets.append(offsets[-1] + c)
    total = offsets[-1] + subtype_counts[-1]
    return offsets, total


# ============================================================
# Single-cell model (M2 baseline)
# ============================================================

class SingleCellModel(nn.Module):
    """Mask-conditioned foundation encoder + ROI pool + linear flat head."""

    def __init__(
        self,
        backbone_name: str = "virchow2",
        pretrained_path: Optional[Path] = None,
        download_pretrained: bool = False,
        in_channels: int = 5,
        morphology_dim: int = 16,
        embed_dim: int = 768,
        num_lineages: int = 3,
        subtype_counts: Sequence[int] = (4, 4, 5),
        lora_blocks: int = 4,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = CellEncoder(
            backbone_name=backbone_name,
            in_channels=in_channels,
            pretrained_path=pretrained_path,
            download_pretrained=download_pretrained,
            lora_blocks=lora_blocks,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        self.pool = MaskedTokenPool()
        self.cell_head = CellEmbeddingHead(
            backbone_dim=self.encoder.feature_dim,
            morphology_dim=morphology_dim,
            out_dim=embed_dim,
            dropout=dropout,
        )
        self.subtype_counts = list(subtype_counts)
        self.flat_offsets, self.total_subtypes = _flat_offsets(self.subtype_counts)
        self.num_lineages = int(num_lineages)
        self.embed_dim = int(embed_dim)

        self.subtype_head = nn.Linear(embed_dim, self.total_subtypes)
        self.lineage_head = nn.Linear(embed_dim, num_lineages)

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    def encode(self, image: torch.Tensor, masks: torch.Tensor, morphology: torch.Tensor):
        """Returns the (B, embed_dim) cell embedding."""
        if image.size(1) + masks.size(1) != self.encoder.in_channels:
            raise RuntimeError(
                f"image channels ({image.size(1)}) + mask channels ({masks.size(1)}) "
                f"!= encoder.in_channels ({self.encoder.in_channels}). Rebuild encoder "
                f"with in_channels={image.size(1) + masks.size(1)}."
            )
        x = torch.cat([image, masks.float()], dim=1)
        tokens = self.encoder(x)
        cls, _reg, patch_grid = self.encoder.split_tokens(tokens)      # patch_grid: (B, gh, gw, D)
        pooled, _w = self.pool(patch_grid, masks)
        embedding = self.cell_head(cls, pooled, morphology)
        return embedding

    def forward(self, batch: dict) -> dict:
        embedding = self.encode(batch["image"], batch["mask"], batch["morph"])
        return {
            "embedding": embedding,
            "subtype_logits": self.subtype_head(embedding),
            "lineage_logits": self.lineage_head(embedding),
        }


# ============================================================
# Full model with graph transformer (M4)
# ============================================================

class CellGraphModel(nn.Module):
    """Mask-conditioned Virchow2 + graph transformer + heads.

    Forward expects the dict produced by `collate_tile_graphs`:
        image:      (N, 3, S, S)
        mask:       (N, 2, S, S)
        morph:      (N, 16)
        edge_index: (2, E)
        edge_attr:  (E, edge_dim)
        batch:      (N,)
    where N = total cells across all tiles in the batch.

    Returns:
        embedding:           (N, embed_dim)  post-graph
        embedding_pre_graph: (N, embed_dim)  pre-graph (for SSL aux at M5)
        subtype_logits:      (N, total_subtypes)
        lineage_logits:      (N, num_lineages)
    """

    def __init__(
        self,
        backbone_name: str = "virchow2",
        pretrained_path: Optional[Path] = None,
        download_pretrained: bool = False,
        in_channels: int = 5,
        morphology_dim: int = 16,
        embed_dim: int = 768,
        num_lineages: int = 3,
        subtype_counts: Sequence[int] = (4, 4, 5),
        lora_blocks: int = 4,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        graph_depth: int = 4,
        graph_heads: int = 8,
        graph_ff_mult: int = 4,
        graph_edge_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        from pipeline.cellgraph.models.graph_transformer import CellGraphTransformer

        self.encoder = CellEncoder(
            backbone_name=backbone_name,
            in_channels=in_channels,
            pretrained_path=pretrained_path,
            download_pretrained=download_pretrained,
            lora_blocks=lora_blocks,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        from pipeline.cellgraph.models.roi_pool import CellEmbeddingHead, MaskedTokenPool
        self.pool = MaskedTokenPool()
        self.cell_head = CellEmbeddingHead(
            backbone_dim=self.encoder.feature_dim,
            morphology_dim=morphology_dim,
            out_dim=embed_dim,
            dropout=dropout,
        )
        self.graph = CellGraphTransformer(
            dim=embed_dim,
            edge_dim=graph_edge_dim,
            depth=graph_depth,
            num_heads=graph_heads,
            ff_mult=graph_ff_mult,
            dropout=dropout,
        )
        self.subtype_counts = list(subtype_counts)
        self.flat_offsets, self.total_subtypes = _flat_offsets(self.subtype_counts)
        self.num_lineages = int(num_lineages)
        self.embed_dim = int(embed_dim)
        self.subtype_head = nn.Linear(embed_dim, self.total_subtypes)
        self.lineage_head = nn.Linear(embed_dim, num_lineages)

        # SSL aux head (M5): predict the pre-graph embedding from the post-graph
        # embedding when the cell's image is masked. We build the head here so
        # that the model can be checkpointed without M5 surgery.
        self.ssl_predictor = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )
        # Learnable [MASK] embedding used to substitute masked cells (M5).
        self.cell_mask_token = nn.Parameter(torch.zeros(embed_dim))
        nn.init.trunc_normal_(self.cell_mask_token, std=0.02)

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    def encode_per_cell(self, image, masks, morph):
        """Encode each cell independently — same as SingleCellModel.encode."""
        if image.size(1) + masks.size(1) != self.encoder.in_channels:
            raise RuntimeError(
                f"image+mask channels ({image.size(1) + masks.size(1)}) != "
                f"encoder.in_channels ({self.encoder.in_channels})"
            )
        x = torch.cat([image, masks.float()], dim=1)
        tokens = self.encoder(x)
        cls, _reg, patch_grid = self.encoder.split_tokens(tokens)
        pooled, _w = self.pool(patch_grid, masks)
        return self.cell_head(cls, pooled, morph)              # (N, embed_dim)

    def forward(
        self,
        batch: dict,
        ssl_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """If `ssl_mask` is given (bool, (N,)), masked cells have their pre-graph
        embedding replaced by `cell_mask_token` BEFORE the graph layer.
        The pre-graph embedding (un-masked) is also returned so the SSL loss
        can regress against it."""
        pre_graph = self.encode_per_cell(batch["image"], batch["mask"], batch["morph"])
        x_in = pre_graph
        if ssl_mask is not None and bool(ssl_mask.any()):
            x_in = pre_graph.clone()
            x_in[ssl_mask] = self.cell_mask_token.to(x_in.dtype)
        post_graph = self.graph(
            x_in, batch["edge_index"], batch["edge_attr"], batch["batch"],
        )
        return {
            "embedding": post_graph,
            "embedding_pre_graph": pre_graph,
            "subtype_logits": self.subtype_head(post_graph),
            "lineage_logits": self.lineage_head(post_graph),
            "ssl_pred": self.ssl_predictor(post_graph),
        }
