"""Diagnostic: how well does Janesick's UMAP separate our 13 classes?

If UMAP is well-separated by class -> Layer 1 aux supervision (H&E embedding
pulled toward UMAP coords) gives a meaningful class-aware signal even
without any gene values. If UMAP is mush -> L1 aux is just noise.

Outputs:
  results/findings/xenium_umap_labels.png   scatter of 13-class UMAP
  results/findings/xenium_umap_purity.txt   k-NN purity stats
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.lib import config as cfg
from pipeline.lib.data_utils import _collect_samples


RE_ID = re.compile(r"cell_(\d+)_")


def main() -> None:
    metadata = cfg.DATA_ROOT / "metadata_code"
    xlsx = metadata / "41467_2023_43458_MOESM4_ESM.xlsx"
    print(f"loading Fig 3e-j from {xlsx.name}...", flush=True)
    l1 = pd.read_excel(xlsx, sheet_name="Fig. 3e-j Xenium")
    l1 = l1.dropna(subset=["UMAP_DIM1", "UMAP_DIM2"]).copy()
    l1["Barcode"] = l1["Barcode"].astype(int)
    l1 = l1.set_index("Barcode")
    print(f"  L1 cells with UMAP: {len(l1):,}")

    samples = _collect_samples(cfg.DATA_ROOT, include_hybrid=False)
    print(f"H&E samples: {len(samples):,}")

    # Build per-cell label vector aligned with H&E barcodes
    rows = []
    lineages = list(cfg.LINEAGES)
    for path, lin_idx, sub_idx in samples:
        m = RE_ID.search(Path(path).name)
        if not m:
            continue
        barcode = int(m.group(1))
        if barcode not in l1.index:
            continue
        lineage = lineages[lin_idx]
        cls = cfg.SUBTYPE_MAP[lineage][sub_idx]
        rows.append((barcode, cls,
                     l1.at[barcode, "UMAP_DIM1"],
                     l1.at[barcode, "UMAP_DIM2"]))
    df = pd.DataFrame(rows, columns=["barcode", "class", "u1", "u2"]).drop_duplicates("barcode")
    print(f"H&E cells joined to UMAP: {len(df):,}  ({100*len(df)/len(samples):.1f}%)")

    # Class ordering: by lineage then by frequency
    classes_in_data = df["class"].value_counts().index.tolist()
    ordered = []
    for lin in lineages:
        for cls in cfg.SUBTYPE_MAP[lin]:
            if cls in classes_in_data:
                ordered.append(cls)

    # ------- scatter -------
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab20", len(ordered))
    for i, cls in enumerate(ordered):
        sub = df[df["class"] == cls]
        ax.scatter(sub["u1"], sub["u2"], s=2, alpha=0.35,
                   color=cmap(i), label=f"{cls}  (n={len(sub):,})", linewidths=0)
    ax.set_xlabel("UMAP_DIM1")
    ax.set_ylabel("UMAP_DIM2")
    ax.set_title("Janesick UMAP coloured by our 13 H&E classes")
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                    fontsize=8, markerscale=4, frameon=False)
    fig.tight_layout()
    out_png = ROOT / "results" / "findings" / "xenium_umap_labels.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")

    # ------- k-NN purity (how often does k=10 nearest neighbour share class?) -------
    print("computing 10-NN purity per class...", flush=True)
    coords = df[["u1", "u2"]].to_numpy(dtype=np.float32)
    labels = df["class"].to_numpy()
    nbr = NearestNeighbors(n_neighbors=11).fit(coords)  # +1 for self
    _, idx = nbr.kneighbors(coords)
    idx = idx[:, 1:]  # drop self
    nbr_labels = labels[idx]
    same = (nbr_labels == labels[:, None]).sum(axis=1) / 10.0

    out_txt = ROOT / "results" / "findings" / "xenium_umap_purity.txt"
    lines = []
    lines.append("UMAP class-purity (k=10 nearest neighbours, same-class fraction)")
    lines.append("=" * 70)
    lines.append(f"Aggregate purity: {same.mean():.3f}  "
                 f"(chance = 1/13 = {1/13:.3f}; perfect = 1.0)")
    lines.append("")
    lines.append(f"{'class':28s} {'n':>7} {'purity':>8} {'top-confused':30s}")
    for cls in ordered:
        mask = labels == cls
        if mask.sum() == 0:
            continue
        p = same[mask].mean()
        nbrs = nbr_labels[mask].ravel()
        cnt = Counter(nbrs)
        cnt.pop(cls, None)
        top = cnt.most_common(1)
        top_str = f"{top[0][0]} ({100*top[0][1]/(mask.sum()*10):.0f}%)" if top else "-"
        lines.append(f"{cls:28s} {int(mask.sum()):>7} {p:>8.3f}  {top_str}")
    out_txt.write_text("\n".join(lines))
    print(f"wrote {out_txt}")
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
