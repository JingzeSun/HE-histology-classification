"""Evaluate Jianhao's ResNet18 stagewise quartet on the canonical test split.

Standalone counterpart to pipeline/stagewise/e2e_test.py, adapted for the
two ways Jianhao's checkpoints differ from the project default:

  1. Vanilla torchvision ResNet18 (no `backbone.` prefix, no projection).
  2. Alphabetical class ordering (label_map_l1.csv / label_map_l2_*.csv).

What it answers: does the 4-checkpoint stagewise actually achieve the
~0.55-0.58 hierarchical accuracy we expect on the test split, or did we
wire something wrong in app/core/inference.py StagewisePredictor?

Usage (from project root):
    python -m scripts.evaluate_stagewise_jianhao \
        --ckpt-dir saved_models/stagewise \
        --test-csv pipeline/stagewise/splits/test.csv \
        --data-root Data \
        --save-dir results/stagewise_jianhao_test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

# Make `pipeline` importable as a top-level package.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision.models as tv_models  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.lib.config import (  # noqa: E402
    EXCLUDED_FOLDERS,
    FOLDER_TO_CANONICAL,
    LINEAGES,
    SUBTYPE_MAP,
)


# ---------------------------------------------------------------------------
# Class layout — must match app/core/types.py canonical order (13 classes)
# ---------------------------------------------------------------------------

SUBTYPES_FLAT: List[str] = (
    SUBTYPE_MAP["Tumour"] + SUBTYPE_MAP["Immune"] + SUBTYPE_MAP["Stromal"]
)  # 13 entries
SUBTYPE_OFFSETS = (0, len(SUBTYPE_MAP["Tumour"]),
                   len(SUBTYPE_MAP["Tumour"]) + len(SUBTYPE_MAP["Immune"]))
NUM_SUBTYPES = len(SUBTYPES_FLAT)
SUBTYPE_TO_GLOBAL = {name: i for i, name in enumerate(SUBTYPES_FLAT)}

# Jianhao's alphabetical orderings → canonical permutations.
# canonical[i] = jianhao_output[PERM[i]]
L1_PERM = (2, 0, 1)                # [Tum, Imm, Str] from [Imm, Str, Tum]
L2_TUMOUR_PERM = (2, 3, 0, 1)      # canonical [Inv, Prolif, DCIS_1, DCIS_2]
L2_IMMUNE_PERM = (3, 0, 1, 2)      # canonical [T, B, Mac1, Mac2]
L2_STROMAL_PERM = (0, 1, 2, 3, 4)  # alphabetical == canonical


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CellTestDataset(Dataset):
    """Reads pipeline/stagewise/splits/test.csv and remaps absolute Linux
    filepaths from the AutoDL training server to local paths under data_root.
    Hybrid / excluded folders are dropped (they have no canonical class)."""

    def __init__(self, csv_path: Path, data_root: Path, image_size: int = 224):
        df = pd.read_csv(csv_path)

        # Drop excluded folders + hybrids that don't map to any of the 13 classes.
        excluded = set(EXCLUDED_FOLDERS) | {
            "Stromal_and_T_Cell_Hybrid",
            "T_Cell_and_Tumor_Hybrid",
        }
        df = df[~df["folder"].isin(excluded)].reset_index(drop=True)

        # Canonical class name (folds CD4+/CD8+ T_Cells into T_Cells).
        df["canonical_class"] = df["folder"].map(
            lambda f: FOLDER_TO_CANONICAL.get(f, f)
        )
        # Filter to the 13 canonical classes only.
        df = df[df["canonical_class"].isin(SUBTYPES_FLAT)].reset_index(drop=True)

        df["global_subtype"] = df["canonical_class"].map(SUBTYPE_TO_GLOBAL).astype(int)
        df["lineage_idx"] = df["global_subtype"].map(_lineage_of_global)
        # Local file path: <data_root>/<folder>/<filename>
        df["local_path"] = df.apply(
            lambda r: data_root / r["folder"] / r["filename"], axis=1,
        )

        # The test.csv was produced on a server with the full Data/ tree.
        # Locally only a subset is usually checked out — filter to files that
        # actually exist instead of crashing in __getitem__.
        n_total = len(df)
        df = df[df["local_path"].map(lambda p: p.exists())].reset_index(drop=True)
        n_kept = len(df)
        if n_kept == 0:
            raise FileNotFoundError(
                f"None of the {n_total} test images were found under {data_root}. "
                f"Either pass --data-root pointing at the full dataset, or run "
                f"this script on the training server."
            )
        if n_kept < n_total:
            print(
                f"WARNING: only {n_kept}/{n_total} test images exist locally. "
                f"Numbers below are computed on this subset — for a fair "
                f"comparison with phikon/flat headlines, run on the full Data/.",
                flush=True,
            )

        self.df = df
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["local_path"]).convert("RGB")
        return (
            self.transform(image),
            int(row["lineage_idx"]),
            int(row["global_subtype"]),
        )


def _lineage_of_global(global_idx: int) -> int:
    if global_idx < SUBTYPE_OFFSETS[1]:
        return 0
    if global_idx < SUBTYPE_OFFSETS[2]:
        return 1
    return 2


# ---------------------------------------------------------------------------
# Checkpoint loading — vanilla ResNet18 with fc swapped to num_classes
# ---------------------------------------------------------------------------

def _build_resnet18(num_classes: int) -> nn.Module:
    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model_state", "model"):
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
    return payload


def _find_sibling(sib_dir: Path, prefix: str) -> Path:
    for ext in ("*.pth", "*.pt"):
        for p in sib_dir.glob(f"{prefix}_{ext}"):
            return p
    raise FileNotFoundError(
        f"No checkpoint found matching {prefix}_*.pth/.pt in {sib_dir}"
    )


def _load_resnet_ckpt(path: Path, device: str) -> Tuple[nn.Module, int]:
    sd = _extract_state_dict(torch.load(path, map_location=device))
    if "fc.weight" not in sd:
        raise ValueError(
            f"Expected vanilla torchvision ResNet18 in {path}; missing fc.weight."
        )
    num_classes = int(sd["fc.weight"].shape[0])
    model = _build_resnet18(num_classes)
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model, num_classes


def load_quartet(ckpt_dir: Path, device: str) -> dict:
    """Load 4 ResNet18 checkpoints from ckpt_dir."""
    l1_path = _find_sibling(ckpt_dir, "l1_lineage")
    tum_path = _find_sibling(ckpt_dir, "l2_tumor")        # US spelling
    imm_path = _find_sibling(ckpt_dir, "l2_immune")
    str_path = _find_sibling(ckpt_dir, "l2_stromal")

    l1, k1 = _load_resnet_ckpt(l1_path, device)
    tum, k_t = _load_resnet_ckpt(tum_path, device)
    imm, k_i = _load_resnet_ckpt(imm_path, device)
    stm, k_s = _load_resnet_ckpt(str_path, device)

    print(f"L1     : {l1_path.name}  num_classes={k1}", flush=True)
    print(f"L2 tum : {tum_path.name}  num_classes={k_t}", flush=True)
    print(f"L2 imm : {imm_path.name}  num_classes={k_i}", flush=True)
    print(f"L2 str : {str_path.name}  num_classes={k_s}", flush=True)
    assert (k1, k_t, k_i, k_s) == (3, 4, 4, 5), (
        f"Unexpected head dims (got {(k1, k_t, k_i, k_s)}, expected (3,4,4,5)). "
        f"Either the ckpts are not the 13-class schema or naming was crossed."
    )

    return {"l1": l1, "tumour": tum, "immune": imm, "stromal": stm}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    z = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def evaluate(loader: DataLoader, models: dict, device: str):
    """Returns (lineage_targets, lineage_preds, subtype_targets, subtype_preds,
    global_probs)."""
    all_lin_t, all_lin_p = [], []
    all_sub_t, all_sub_p = [], []
    all_probs = []

    for i, (images, lin_t, sub_t) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        with torch.no_grad():
            l1_raw = models["l1"](images).cpu().numpy()        # (B, 3) jianhao order
            tum_raw = models["tumour"](images).cpu().numpy()   # (B, 4)
            imm_raw = models["immune"](images).cpu().numpy()   # (B, 4)
            str_raw = models["stromal"](images).cpu().numpy()  # (B, 5)

        # Permute every head into canonical order, batched.
        l1 = l1_raw[:, list(L1_PERM)]
        tum = tum_raw[:, list(L2_TUMOUR_PERM)]
        imm = imm_raw[:, list(L2_IMMUNE_PERM)]
        stm = str_raw[:, list(L2_STROMAL_PERM)]

        lin_probs = _softmax(l1)                                # (B, 3)
        tum_probs = _softmax(tum)
        imm_probs = _softmax(imm)
        str_probs = _softmax(stm)

        # Soft routing: P(global) = P(lineage) * P(subtype | lineage)
        B = lin_probs.shape[0]
        gprob = np.zeros((B, NUM_SUBTYPES), dtype=np.float64)
        gprob[:, 0:4] = lin_probs[:, 0:1] * tum_probs
        gprob[:, 4:8] = lin_probs[:, 1:2] * imm_probs
        gprob[:, 8:13] = lin_probs[:, 2:3] * str_probs
        gprob /= gprob.sum(axis=1, keepdims=True).clip(min=1e-12)

        sub_p = gprob.argmax(axis=1)
        lin_p = np.array([_lineage_of_global(int(s)) for s in sub_p])

        all_lin_t.append(lin_t.numpy()); all_lin_p.append(lin_p)
        all_sub_t.append(sub_t.numpy()); all_sub_p.append(sub_p)
        all_probs.append(gprob)

        if (i + 1) % 20 == 0 or i == 0:
            print(f"  batch {i+1}/{len(loader)}", flush=True)

    return (
        np.concatenate(all_lin_t), np.concatenate(all_lin_p),
        np.concatenate(all_sub_t), np.concatenate(all_sub_p),
        np.concatenate(all_probs),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_summary(out_dir: Path, lin_t, lin_p, sub_t, sub_p, n_total: int):
    out_dir.mkdir(parents=True, exist_ok=True)

    lin_acc = accuracy_score(lin_t, lin_p)
    sub_acc = accuracy_score(sub_t, sub_p)
    macro_f1 = f1_score(sub_t, sub_p, average="macro", zero_division=0)
    weighted_f1 = f1_score(sub_t, sub_p, average="weighted", zero_division=0)

    # Hierarchical accuracy: both lineage and subtype have to be correct.
    hier_correct = ((lin_t == lin_p) & (sub_t == sub_p)).sum()
    hier_acc = hier_correct / n_total

    summary_path = out_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("Jianhao stagewise (ResNet18 quartet, alphabetical → canonical)\n")
        f.write("=" * 70 + "\n")
        f.write(f"Test samples            : {n_total}\n")
        f.write(f"Lineage accuracy        : {lin_acc:.4f}\n")
        f.write(f"Subtype accuracy        : {sub_acc:.4f}\n")
        f.write(f"Hierarchical accuracy   : {hier_acc:.4f}\n")
        f.write(f"Subtype macro F1        : {macro_f1:.4f}\n")
        f.write(f"Subtype weighted F1     : {weighted_f1:.4f}\n\n")

        # Per-class report (subtype level)
        f.write("Per-class precision / recall / F1 (subtype):\n")
        f.write(classification_report(
            sub_t, sub_p,
            labels=list(range(NUM_SUBTYPES)),
            target_names=list(SUBTYPES_FLAT),
            digits=4, zero_division=0,
        ))

    print(f"\nWrote {summary_path}", flush=True)
    return {
        "lineage_acc": lin_acc, "subtype_acc": sub_acc,
        "hier_acc": hier_acc, "macro_f1": macro_f1, "wt_f1": weighted_f1,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", type=Path,
                   default=_PROJECT_ROOT / "saved_models" / "stagewise")
    p.add_argument("--test-csv", type=Path,
                   default=_PROJECT_ROOT / "pipeline" / "stagewise" / "splits" / "test.csv")
    p.add_argument("--data-root", type=Path,
                   default=_PROJECT_ROOT / "Data")
    p.add_argument("--save-dir", type=Path,
                   default=_PROJECT_ROOT / "results" / "stagewise_jianhao_test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-samples", type=int, default=0,
                   help="Cap test set for fast smoke-test (0 = all).")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    print(f"Loading checkpoints from {args.ckpt_dir}", flush=True)
    models = load_quartet(args.ckpt_dir, device)

    print(f"\nLoading test CSV: {args.test_csv}", flush=True)
    ds = CellTestDataset(args.test_csv, args.data_root)
    if args.max_samples > 0:
        ds.df = ds.df.iloc[: args.max_samples].reset_index(drop=True)
    print(f"Test samples (after filtering): {len(ds)}", flush=True)

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device == "cuda"),
    )

    t0 = time.time()
    lin_t, lin_p, sub_t, sub_p, _ = evaluate(loader, models, device)
    elapsed = time.time() - t0
    print(f"\nForward pass took {elapsed:.1f}s ({len(ds)/elapsed:.1f} samples/s)", flush=True)

    metrics = write_summary(args.save_dir, lin_t, lin_p, sub_t, sub_p, len(ds))

    print("\nHeadline numbers:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
