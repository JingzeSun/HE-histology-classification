"""Smoke test for Direction B (Xenium aux supervision).

Goal: verify the H&E↔xlsx Barcode join actually works end-to-end through
a PyTorch DataLoader, and that the per-cell aux targets + masks come out
with the shapes / coverage we expect.

Layer 1: Fig 3e-j sheet — UMAP_DIM1/2 (z-scored). Should be 100% cover.
Layer 2: Fig 4b-d sheet — 12-gene IHC subset (log1p + z-scored). ~53%.

If this prints sensible values without crashing, Direction B is loadable.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.lib import config as cfg
from pipeline.lib.data_utils import _collect_samples


IHC_MARKERS = (
    "TRAC", "CD8A", "MZB1", "CD68", "PECAM1", "VWF",
    "ACTA2", "MYLK", "KRT15", "FOXA1", "GATA3", "POSTN",
)
RE_ID = re.compile(r"cell_(\d+)_")


def _find_sheet(xls: pd.ExcelFile, *needles: str) -> str:
    needles_low = [n.lower() for n in needles]
    for s in xls.sheet_names:
        sl = s.lower()
        if all(n in sl for n in needles_low):
            return s
    raise RuntimeError(f"No sheet matching {needles!r} in {xls.sheet_names}")


class XeniumAuxLookup:
    """Loads both aux layers once; O(1) per-Barcode lookup afterwards."""

    def __init__(self, xlsx_path: Path, genes=IHC_MARKERS):
        xls = pd.ExcelFile(xlsx_path)

        # ---- Layer 1: UMAP ----
        l1_sheet = _find_sheet(xls, "fig", "3e-j")
        l1_raw = pd.read_excel(xls, sheet_name=l1_sheet)
        n_raw = len(l1_raw)
        l1 = l1_raw.dropna(subset=["UMAP_DIM1", "UMAP_DIM2"]).copy()
        n_dropped = n_raw - len(l1)
        if n_dropped:
            print(f"[smoke] dropped {n_dropped} L1 rows with NaN UMAP "
                  f"({100*n_dropped/n_raw:.2f}%)")
        l1 = l1.set_index(l1["Barcode"].astype(int))
        umap = l1[["UMAP_DIM1", "UMAP_DIM2"]].to_numpy(dtype=np.float32)
        umap_mu = umap.mean(axis=0)
        umap_sd = umap.std(axis=0)
        umap_sd[umap_sd < 1e-6] = 1.0
        self.umap_z = ((umap - umap_mu) / umap_sd).astype(np.float32)
        self.l1_idx = {int(b): i for i, b in enumerate(l1.index.tolist())}
        self.n_l1 = len(self.l1_idx)

        # ---- Layer 2: genes ----
        l2_sheet = _find_sheet(xls, "fig", "4b-d")
        l2 = pd.read_excel(xls, sheet_name=l2_sheet)
        non_gene = {"Barcode", "ROI_Membership", "celltype",
                    "x_centroid", "y_centroid"}
        all_genes = [c for c in l2.columns if c not in non_gene]
        missing = [g for g in genes if g not in all_genes]
        if missing:
            raise ValueError(
                f"Genes not in Fig 4b-d: {missing}\nAvailable: {all_genes}"
            )
        l2 = l2.set_index(l2["Barcode"].astype(int))
        gene_raw = l2[list(genes)].to_numpy(dtype=np.float32)
        gene_log = np.log1p(gene_raw)
        gene_mu = gene_log.mean(axis=0)
        gene_sd = gene_log.std(axis=0)
        gene_sd[gene_sd < 1e-6] = 1.0
        self.gene_z = ((gene_log - gene_mu) / gene_sd).astype(np.float32)
        self.l2_idx = {int(b): i for i, b in enumerate(l2.index.tolist())}
        self.n_l2 = len(self.l2_idx)
        self.genes = list(genes)
        self.n_genes = len(genes)

    def lookup(self, barcode: int):
        i1 = self.l1_idx.get(barcode)
        if i1 is None:
            umap = np.zeros(2, dtype=np.float32)
            umap_mask = np.float32(0.0)
        else:
            umap = self.umap_z[i1]
            umap_mask = np.float32(1.0)
        i2 = self.l2_idx.get(barcode)
        if i2 is None:
            gene = np.zeros(self.n_genes, dtype=np.float32)
            gene_mask = np.float32(0.0)
        else:
            gene = self.gene_z[i2]
            gene_mask = np.float32(1.0)
        return umap, umap_mask, gene, gene_mask


class HEAuxDataset(Dataset):
    """H&E sample list -> (barcode, label, umap, umap_mask, gene, gene_mask).

    Note: image pixels are NOT loaded — this smoke test only validates the
    aux-target join. A real run would fold this lookup into the existing
    H&E dataset's __getitem__.
    """

    def __init__(self, samples, lookup: XeniumAuxLookup):
        self.samples = samples
        self.lookup = lookup

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, lin, sub = self.samples[idx]
        m = RE_ID.search(Path(path).name)
        barcode = int(m.group(1)) if m else -1
        umap, umap_mask, gene, gene_mask = self.lookup.lookup(barcode)
        return {
            "barcode":   torch.tensor(barcode, dtype=torch.long),
            "lineage":   torch.tensor(lin, dtype=torch.long),
            "subtype":   torch.tensor(sub, dtype=torch.long),
            "umap":      torch.from_numpy(umap),
            "umap_mask": torch.tensor(umap_mask),
            "gene":      torch.from_numpy(gene),
            "gene_mask": torch.tensor(gene_mask),
        }


def main() -> None:
    xlsx = cfg.DATA_ROOT / "metadata_code" / "41467_2023_43458_MOESM4_ESM.xlsx"
    print(f"[smoke] loading aux tables from {xlsx.name}...", flush=True)
    t0 = time.time()
    lookup = XeniumAuxLookup(xlsx, genes=IHC_MARKERS)
    print(f"[smoke] loaded in {time.time()-t0:.1f}s")
    print(f"        L1 (UMAP)  : {lookup.n_l1:,} cells")
    print(f"        L2 (genes) : {lookup.n_l2:,} cells × {lookup.n_genes} genes "
          f"({', '.join(lookup.genes)})")
    print()

    samples = _collect_samples(cfg.DATA_ROOT, include_hybrid=False)
    print(f"[smoke] H&E samples: {len(samples):,}")
    ds = HEAuxDataset(samples, lookup)
    loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=0)

    # Iterate 10 batches and tally mask coverage
    n_seen, n_l1, n_l2 = 0, 0, 0
    first_l1_only = None  # example of UMAP-hit but gene-miss
    first_both = None     # example of both layers hit
    for i, batch in enumerate(loader):
        umap_m = batch["umap_mask"]
        gene_m = batch["gene_mask"]
        n_seen += umap_m.shape[0]
        n_l1 += int(umap_m.sum().item())
        n_l2 += int(gene_m.sum().item())

        if i == 0:
            print("[smoke] batch 0 shapes:")
            for k, v in batch.items():
                print(f"        {k:10s} {tuple(v.shape)}  dtype={v.dtype}")
            print()

        if first_l1_only is None:
            for j in range(umap_m.shape[0]):
                if umap_m[j].item() == 1.0 and gene_m[j].item() == 0.0:
                    first_l1_only = (i, j, batch)
                    break
        if first_both is None:
            for j in range(umap_m.shape[0]):
                if umap_m[j].item() == 1.0 and gene_m[j].item() == 1.0:
                    first_both = (i, j, batch)
                    break
        if i >= 9:
            break

    print(f"[smoke] across {n_seen:,} samples (10 batches):")
    print(f"        L1 hit: {n_l1}/{n_seen} = {100*n_l1/n_seen:5.1f}%   (expected 100%)")
    print(f"        L2 hit: {n_l2}/{n_seen} = {100*n_l2/n_seen:5.1f}%   (expected ~53%)")
    print()

    if first_both is not None:
        i, j, b = first_both
        print(f"[smoke] L1+L2 example (batch {i}, idx {j}):")
        print(f"        barcode  : {b['barcode'][j].item()}")
        print(f"        lineage  : {b['lineage'][j].item()}  subtype : {b['subtype'][j].item()}")
        print(f"        umap (z) : {b['umap'][j].numpy()}  mask={b['umap_mask'][j].item()}")
        print(f"        gene[:4] : {b['gene'][j, :4].numpy()}  mask={b['gene_mask'][j].item()}")
        print()

    if first_l1_only is not None:
        i, j, b = first_l1_only
        print(f"[smoke] L1-only example (gene masked):")
        print(f"        barcode  : {b['barcode'][j].item()}")
        print(f"        umap (z) : {b['umap'][j].numpy()}  mask={b['umap_mask'][j].item()}")
        print(f"        gene[:4] : {b['gene'][j, :4].numpy()}  mask={b['gene_mask'][j].item()}  "
              f"(should all be 0)")
        print()

    # Tiny synthetic loss to prove masked aux loss back-propagates cleanly
    print("[smoke] checking masked aux loss back-prop...")
    fake_pred_umap = torch.zeros_like(batch["umap"], requires_grad=True)
    fake_pred_gene = torch.zeros_like(batch["gene"], requires_grad=True)
    loss_umap_per = ((fake_pred_umap - batch["umap"]) ** 2).mean(dim=-1)
    loss_gene_per = ((fake_pred_gene - batch["gene"]) ** 2).mean(dim=-1)
    n_l1_b = batch["umap_mask"].sum().clamp(min=1)
    n_l2_b = batch["gene_mask"].sum().clamp(min=1)
    loss_l1 = (loss_umap_per * batch["umap_mask"]).sum() / n_l1_b
    loss_l2 = (loss_gene_per * batch["gene_mask"]).sum() / n_l2_b
    total = loss_l1 + 0.5 * loss_l2
    total.backward()
    print(f"        loss_L1={loss_l1.item():.4f}  loss_L2={loss_l2.item():.4f}  "
          f"total={total.item():.4f}")
    print(f"        grads OK: pred_umap.grad nonzero = "
          f"{(fake_pred_umap.grad.abs() > 0).any().item()}, "
          f"pred_gene.grad nonzero = {(fake_pred_gene.grad.abs() > 0).any().item()}")
    print()
    print("[smoke] OK -- aux-target join, masking, and gradient flow all working.")


if __name__ == "__main__":
    main()
