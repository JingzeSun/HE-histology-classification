"""
Step 1 — Feature Extraction (run on server)
=============================================
Extracts HOG features and ViT backbone embeddings for one or all lineages,
applies PCA on the server, then saves small .npy arrays so pca_evaluation.py
can be run locally with no data and no large files.

Usage:
    python pca/extract_hog_features.py --lineage immune
    python pca/extract_hog_features.py --lineage stromal
    python pca/extract_hog_features.py --lineage tumour
    python pca/extract_hog_features.py --lineage all      # runs all three

    # With custom paths:
    python pca/extract_hog_features.py --lineage immune \
        --data-dir /path/to/Data \
        --model-path /path/to/vit_hierarchical.pt

Outputs saved to pca/features/<lineage>/:
    hog_pca_coords.npy  (N, n_pca)  float32   PCA-reduced HOG coords
    hog_evr.npy         (n_pca,)    float32   explained variance ratios
    cnn_pca_coords.npy  (N, n_pca)  float32   [if model found]
    cnn_evr.npy         (n_pca,)    float32   [if model found]
    labels.npy          (N,)        str
    image_paths.npy     (N,)        str

These files are ~800 KB per lineage (vs 50-70 MB for raw features).
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
# Make pipeline.* importable as a package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Lineage definitions ────────────────────────────────────────────────────────
LINEAGE_SUBTYPES = {
    "immune":  ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"],
    "stromal": ["Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal"],
    "tumour":  ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
}

TARGET_SIZE   = 100
MAX_PER_CLASS = 800


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lineage", choices=["immune", "stromal", "tumour", "all"],
                   default="all", help="Which lineage to extract (default: all)")
    p.add_argument("--data-dir",   type=str, default=None)
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    p.add_argument("--n-pca", type=int, default=50,
                   help="Number of PCA components to save (default: 50)")
    p.add_argument("--no-cnn", action="store_true",
                   help="Skip CNN extraction (HOG only, much faster)")
    return p.parse_args()


def _load_images(subtypes: list, data_root: Path, max_per_class: int):
    from PIL import Image
    images, labels, paths = [], [], []
    rng = np.random.default_rng(42)
    for subtype in subtypes:
        folder = data_root / subtype
        if not folder.exists():
            print(f"  WARNING: {folder} not found — skipping")
            continue
        img_paths = sorted(folder.glob("*.png"))
        if len(img_paths) > max_per_class:
            img_paths = rng.choice(img_paths, max_per_class, replace=False).tolist()
        for p in img_paths:
            img = Image.open(p).convert("RGB")
            if img.size != (TARGET_SIZE, TARGET_SIZE):
                img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
            images.append(np.array(img))
            labels.append(subtype)
            paths.append(str(p))
        print(f"  {subtype:<25}: {len(img_paths):>5} images")
    return np.array(images, dtype=np.uint8), np.array(labels), np.array(paths)


def _extract_hog(images: np.ndarray) -> np.ndarray:
    from skimage.feature import hog
    feats = []
    n = len(images)
    for i, img in enumerate(images):
        feats.append(hog(img, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), channel_axis=-1,
                         feature_vector=True))
        if (i + 1) % 500 == 0:
            print(f"    HOG {i+1}/{n}", end="\r")
    return np.array(feats, dtype=np.float32)


def _extract_cnn(images: np.ndarray, model_path: Path) -> np.ndarray:
    import torch
    import torchvision.transforms as T
    from pipeline.baseline.models.vit_hierarchy import HierarchicalViT
    from pipeline.lib import config as cfg

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = HierarchicalViT(
        num_lineages=len(cfg.LINEAGES),
        subtype_counts=[len(cfg.SUBTYPE_MAP[l]) for l in cfg.LINEAGES],
        mlp_head=False,
    )
    ckpt  = torch.load(model_path, map_location=device, weights_only=True)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    batch_size = 64
    cnn_feats = []
    n = len(images)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = torch.stack(
                [transform(img) for img in images[start:start + batch_size]]
            ).to(device)
            emb = model.projection(model.backbone(batch))
            cnn_feats.append(emb.cpu().numpy())
            print(f"    CNN {min(start + batch_size, n):>4}/{n}", end="\r")
    return np.vstack(cnn_feats).astype(np.float32)


def extract_one(lineage: str, data_root: Path, model_path: Path,
                max_per_class: int, no_cnn: bool, n_pca: int = 50):
    import warnings
    warnings.filterwarnings("ignore")

    out_dir  = SCRIPT_DIR / "features" / lineage
    out_dir.mkdir(parents=True, exist_ok=True)
    subtypes = LINEAGE_SUBTYPES[lineage]

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Lineage: {lineage.upper()}  ({len(subtypes)} subtypes)")
    print(f"Output : {out_dir}")
    print(sep)

    images, labels, paths = _load_images(subtypes, data_root, max_per_class)
    if len(images) == 0:
        print(f"  No images found for {lineage} — skipping.")
        return

    n = len(images)
    print(f"\n  Total: {n} images  shape={images.shape}")

    print("\n  Extracting HOG features ...")
    x_hog = _extract_hog(images)
    print(f"\n  HOG matrix: {x_hog.shape}  — applying PCA (n={n_pca}) on server ...")
    n_comp_hog = min(n_pca, x_hog.shape[1], n - 1)
    pca_hog = PCA(n_components=n_comp_hog, random_state=42)
    x_hog_pca = pca_hog.fit_transform(StandardScaler().fit_transform(x_hog))
    evr_hog   = pca_hog.explained_variance_ratio_
    ev90_hog  = int(np.searchsorted(np.cumsum(evr_hog) * 100, 90)) + 1
    print(f"  HOG PCA coords: {x_hog_pca.shape}  (PCs for 90% var: {ev90_hog})")
    np.save(out_dir / "hog_pca_coords.npy", x_hog_pca)
    np.save(out_dir / "hog_evr.npy",        evr_hog)
    np.save(out_dir / "labels.npy",          labels)
    np.save(out_dir / "image_paths.npy",     paths)
    print("  Saved hog_pca_coords.npy  hog_evr.npy  labels.npy  image_paths.npy")

    if no_cnn:
        print("  Skipping CNN (--no-cnn)")
    elif not model_path.exists():
        print(f"  WARNING: {model_path} not found — skipping CNN")
        print("  Train first: python pipeline/baseline/run_train.py --type 1 --model vit --epochs 30")
    else:
        print("\n  Extracting CNN features (hierarchical ViT backbone) ...")
        try:
            x_cnn = _extract_cnn(images, model_path)
            print(f"\n  CNN matrix: {x_cnn.shape}  — applying PCA (n={n_pca}) on server ...")
            n_comp_cnn = min(n_pca, x_cnn.shape[1], n - 1)
            pca_cnn    = PCA(n_components=n_comp_cnn, random_state=42)
            x_cnn_pca  = pca_cnn.fit_transform(x_cnn)
            evr_cnn    = pca_cnn.explained_variance_ratio_
            ev90_cnn   = int(np.searchsorted(np.cumsum(evr_cnn) * 100, 90)) + 1
            print(f"  CNN PCA coords: {x_cnn_pca.shape}  (PCs for 90% var: {ev90_cnn})")
            np.save(out_dir / "cnn_pca_coords.npy", x_cnn_pca)
            np.save(out_dir / "cnn_evr.npy",        evr_cnn)
            print("  Saved cnn_pca_coords.npy  cnn_evr.npy")
        except Exception as e:
            print(f"  CNN failed: {e}")
            import traceback
            traceback.print_exc()

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n  Done — {lineage.upper()}")
    for f in sorted(out_dir.iterdir()):
        arr = np.load(f, allow_pickle=True)
        mb  = arr.nbytes / 1024 / 1024
        print(f"    {f.name:<30} shape={arr.shape}  ({mb:.2f} MB)")


def main():
    args  = parse_args()
    data_root  = Path(args.data_dir)  if args.data_dir   else PROJECT_ROOT / "Data"
    model_path = Path(args.model_path) if args.model_path else (
        PROJECT_ROOT / "saved_models" / "vit_hierarchical.pt"
    )

    targets = list(LINEAGE_SUBTYPES.keys()) if args.lineage == "all" else [args.lineage]
    for lineage in targets:
        extract_one(lineage, data_root, model_path, args.max_per_class, args.no_cnn, args.n_pca)

    print("\n" + "="*60)
    print("All extractions complete.")
    print("Copy pca/features/ to local machine, then run:")
    for t in targets:
        print(f"  python pca/pca_evaluation.py --lineage {t}")
    print("="*60)


if __name__ == "__main__":
    main()
