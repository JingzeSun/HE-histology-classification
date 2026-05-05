"""(SKELETON — TO BE IMPLEMENTED)

Three model variants for the gene-only / multimodal experiments.

  GeneMLP            — full panel (~313 genes) → MLP → 13 classes.
                        Expected accuracy ~0.95 (upper bound — labels were
                        derived from these counts so this is near-trivial).

  MarkerSubsetMLP    — 12-gene subset → smaller MLP → 13 classes.
                        Expected accuracy ~0.85. **The headline experiment**:
                        a routine IHC panel (12 markers) outperforms H&E ViT
                        by ~25 pp. Quantifies the H&E information gap.

  MultimodalFusion   — concat(ViT-CLS embedding, gene_vec) → MLP → 13 classes.
                        Expected accuracy ≈ GeneMLP. Demonstrates that once
                        gene counts are present, H&E adds negligible signal.

All three use a small MLP head; backbone (when applicable) is a frozen
ViT identical to the e2e v4 model so we're not measuring backbone capacity.
"""
# import torch
# from torch import nn


# class GeneMLP(nn.Module):
#     def __init__(self, n_genes: int, num_classes: int = 13,
#                  hidden_dims=(256, 128), dropout: float = 0.3):
#         super().__init__()
#         layers = []
#         prev = n_genes
#         for h in hidden_dims:
#             layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
#             prev = h
#         layers.append(nn.Linear(prev, num_classes))
#         self.net = nn.Sequential(*layers)
#
#     def forward(self, x):
#         return self.net(x)


# class MarkerSubsetMLP(nn.Module):
#     """Same as GeneMLP but with smaller hidden dims since input is small."""
#     def __init__(self, n_markers: int = 12, num_classes: int = 13,
#                  hidden_dims=(64, 32), dropout: float = 0.2):
#         ...


# class MultimodalFusion(nn.Module):
#     """ViT-CLS feature (768) + gene vector → fusion MLP → classes.
#
#     Backbone is frozen / loaded from saved e2e v4 checkpoint (we only
#     train the fusion head; this isolates the contribution of gene
#     information from any backbone fine-tuning).
#     """
#     def __init__(self, n_genes: int, num_classes: int = 13,
#                  vit_dim: int = 768, fusion_dim: int = 256, dropout: float = 0.3):
#         ...
#     def forward(self, image, gene_vec):
#         vit_feat = self.backbone(image)            # (B, 768)
#         fused = torch.cat([vit_feat, gene_vec], dim=1)
#         return self.head(fused)
