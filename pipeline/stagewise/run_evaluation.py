"""
Hierarchical Pipeline — Stage 3: Chained inference + evaluation.

Loads the L1 lineage classifier and the three L2 subtype classifiers trained by
run_train.py, runs L1 -> L2 chained inference on the test split, then computes
exactly the same metrics and plots as pipeline/baseline/run_evaluation.py so the two
pipelines can be compared apples-to-apples.

Usage:
    python run_evaluation.py --backbone vit --splits-dir splits/ \
        --checkpoint-dir ../saved_models/stagewise \
        --save-dir ../results/stagewise_eval_vit
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

# Make `pipeline` importable as a top-level package whether the script is run
# directly (`python pipeline/stagewise/run_evaluation.py`) or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix as sk_confusion_matrix  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.lib import config as baseline_config  # noqa: E402
from pipeline.lib.evaluation.gradcam import ScoreCAM, select_target_layer  # noqa: E402
from pipeline.lib.evaluation.metrics import (  # noqa: E402
    compute_lineage_metrics,
    compute_subtype_metrics,
    expected_calibration_error,
    hierarchical_accuracy_result,
    top_k_accuracy,
)
from pipeline.lib.evaluation.visualization import (  # noqa: E402
    overlay_cam_on_image,
    plot_confusion_matrix,
    plot_reliability_diagram,
)

from pipeline.stagewise.models import FlatClassifier, create_flat_model  # noqa: E402
from pipeline.stagewise.run_train import _build_transforms  # noqa: E402

DEVICE = baseline_config.DEVICE
NUM_WORKERS = baseline_config.NUM_WORKERS
IMAGE_SIZE = baseline_config.IMAGE_SIZE
LINEAGES = baseline_config.LINEAGES                # ["Tumour", "Immune", "Stromal"]
SUBTYPE_MAP = baseline_config.SUBTYPE_MAP


# ------------------------------------------------------------
# Test dataset returning (image, lineage_idx, subtype_local_idx) plus the path
# in the same order so we can render Score-CAM on the original images.
# Lineage index is taken in the order baseline expects (config.LINEAGES).
# ------------------------------------------------------------
class StagewiseTestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.lineage_to_baseline_idx = {name: i for i, name in enumerate(LINEAGES)}
        # Local subtype index within each lineage as baseline orders them.
        self.local_subtype_idx = {
            lineage: {name: i for i, name in enumerate(SUBTYPE_MAP[lineage])}
            for lineage in LINEAGES
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        img = self.transform(img)
        lineage_idx = self.lineage_to_baseline_idx[row["lineage"]]
        subtype_local_idx = self.local_subtype_idx[row["lineage"]][row["class_name"]]
        return img, lineage_idx, subtype_local_idx


# ------------------------------------------------------------
# Adapter so ScoreCAM (which reads output["lineage"]) works on FlatClassifier.
# ------------------------------------------------------------
class _CAMAdapter(nn.Module):
    def __init__(self, flat_model: FlatClassifier):
        super().__init__()
        self.inner = flat_model
        # Expose attributes that select_target_layer() expects.
        if hasattr(flat_model, "backbone"):
            self.backbone = flat_model.backbone
        if hasattr(flat_model, "features"):
            self.features = flat_model.features

    def forward(self, x):
        out = self.inner(x)
        return {"lineage": out["logits"]}


# ------------------------------------------------------------
# Helpers — the L2 classifier output for a given lineage may have a different
# label ordering than baseline's local SUBTYPE_LOCAL_INDEX. We ensure both align
# by reading splits/label_map_l2_<lineage>.csv and remapping logits at inference
# time onto the baseline ordering.
# ------------------------------------------------------------
def _l2_remap_indices(splits_dir: Path, lineage: str):
    df = pd.read_csv(splits_dir / f"label_map_l2_{lineage}.csv").sort_values("label")
    label_names_l2 = df["class_name"].tolist()  # ordering used at training time
    target_order = SUBTYPE_MAP[lineage]          # ordering baseline metrics expect
    # logits index of class i (in target order) within trained-model logits.
    return [label_names_l2.index(name) for name in target_order], label_names_l2


def _load_flat_classifier(ckpt_path: Path, backbone: str, num_classes: int):
    model = create_flat_model(backbone=backbone, num_classes=num_classes).to(DEVICE)
    payload = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    model.load_state_dict(state)
    model.eval()
    return model


# ------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Stagewise hierarchical evaluation (chained L1->L2 inference).")
    p.add_argument("--model", dest="model", choices=("resnet", "vit", "mobilenet"), required=True,
                   help="Backbone identifier (aligned with baseline --model).")
    p.add_argument("--backbone", dest="model", choices=("resnet", "vit", "mobilenet"),
                   default=argparse.SUPPRESS,
                   help="Deprecated alias for --model; will be removed in a future release.")
    p.add_argument("--splits-dir", type=str, default="splits")
    p.add_argument("--checkpoint-dir", type=str,
                   default=str(baseline_config.MODEL_ROOT / "stagewise"),
                   help="Directory containing l1_lineage_<model>/, l2_<lineage>_<model>/ subfolders.")
    p.add_argument("--save-dir", type=str, default=None,
                   help="Output directory. Defaults to <repo>/results/stagewise_eval_<model>/.")
    p.add_argument("--batch-size", type=int, default=baseline_config.BATCH_SIZE)
    p.add_argument("--cam-count", type=int, default=6)
    p.add_argument("--max-test-samples", type=int, default=None)
    p.add_argument("--include-flat", action="store_true",
                   help="Also evaluate the flat 14-class model and write flat_evaluation_summary.txt.")
    p.add_argument("--save-inference-dump", action="store_true",
                   help="Pickle raw logits/targets for re-plotting without re-running models.")
    args = p.parse_args()
    if any(tok == "--backbone" for tok in __import__("sys").argv):
        import warnings
        warnings.warn("--backbone is deprecated; use --model instead.", DeprecationWarning, stacklevel=2)
    return args


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    args = parse_args()
    splits_dir = Path(args.splits_dir).resolve()
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    save_dir = Path(args.save_dir).resolve() if args.save_dir else (
        baseline_config.RESULT_ROOT / f"stagewise_eval_{args.model}"
    ).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    cam_dir = save_dir / "cams"
    cam_dir.mkdir(parents=True, exist_ok=True)

    print(f"Backbone : {args.model}")
    print(f"Splits   : {splits_dir}")
    print(f"Models   : {ckpt_dir}")
    print(f"Output   : {save_dir}")

    # ------------------------------------------------------------
    # Load test split + dataset/dataloader
    # ------------------------------------------------------------
    df_test = pd.read_csv(splits_dir / "test.csv")
    if args.max_test_samples is not None and 0 < args.max_test_samples < len(df_test):
        df_test = df_test.sample(args.max_test_samples, random_state=42).reset_index(drop=True)
        print(f"Subsampled test set to {len(df_test)} samples.")

    _, eval_t = _build_transforms(augment=False)
    dataset = StagewiseTestDataset(df_test, transform=eval_t)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=False)
    print(f"Test samples: {len(dataset)} | batches: {len(loader)}")

    # ------------------------------------------------------------
    # Load L1 + 3 L2 models
    # ------------------------------------------------------------
    l1_label_names = pd.read_csv(splits_dir / "label_map_l1.csv").sort_values("label")["lineage"].tolist()
    if l1_label_names != sorted(LINEAGES):
        print(f"WARNING: L1 label order ({l1_label_names}) != baseline order ({LINEAGES}); "
              "logits will be permuted.")
    # Permutation from trained-L1 ordering to baseline ordering.
    l1_perm = [l1_label_names.index(name) for name in LINEAGES]

    l1_model = _load_flat_classifier(ckpt_dir / f"l1_lineage_{args.model}" / "best_checkpoint.pt",
                                     args.model, num_classes=len(l1_label_names))

    l2_models = {}
    l2_perms = {}
    for lineage in LINEAGES:
        ckpt = ckpt_dir / f"l2_{lineage.lower()}_{args.model}" / "best_checkpoint.pt"
        perm, l2_train_names = _l2_remap_indices(splits_dir, lineage)
        l2_models[lineage] = _load_flat_classifier(ckpt, args.model, num_classes=len(l2_train_names))
        l2_perms[lineage] = perm

    # ------------------------------------------------------------
    # Phase 1 — chained inference
    # ------------------------------------------------------------
    print("\nRunning L1 + L2 inference...")
    t0 = time.time()
    lineage_logits_all = []
    lineage_targets_all = []
    subtype_targets_all = []
    subtype_logits_per_sample = []
    sample_paths = []
    images_for_cam = []

    sample_cursor = 0
    with torch.no_grad():
        for batch_idx, (images, lineage_targets, subtype_targets) in enumerate(loader, start=1):
            images = images.to(DEVICE)
            n = images.size(0)

            l1_out = l1_model(images)["logits"].cpu().numpy()  # (n, 3) in trained order
            l1_out_baseline = l1_out[:, l1_perm]

            # All three L2 heads on the full batch (cheap, parallelizable).
            l2_out_baseline = {}
            for lineage in LINEAGES:
                logits = l2_models[lineage](images)["logits"].cpu().numpy()  # (n, k_trained)
                # Reorder columns to baseline SUBTYPE_MAP[lineage] order.
                l2_out_baseline[lineage] = logits[:, l2_perms[lineage]]

            for i in range(n):
                row = {}
                for lin_idx, lineage in enumerate(LINEAGES):
                    row[f"lineage_{lin_idx}"] = l2_out_baseline[lineage][i]
                subtype_logits_per_sample.append(row)

            lineage_logits_all.append(l1_out_baseline)
            lineage_targets_all.append(lineage_targets.numpy())
            subtype_targets_all.append(subtype_targets.numpy())
            sample_paths.extend([df_test.iloc[sample_cursor + j]["filepath"] for j in range(n)])
            sample_cursor += n

            if len(images_for_cam) < args.cam_count:
                take = max(0, args.cam_count - len(images_for_cam))
                images_for_cam.extend(images[:take].cpu())

            if batch_idx % 10 == 0 or batch_idx == len(loader):
                print(f"  batch {batch_idx}/{len(loader)} ({time.time() - t0:.1f}s)")

    lineage_logits = np.concatenate(lineage_logits_all, axis=0)
    lineage_targets = np.concatenate(lineage_targets_all, axis=0)
    subtype_targets = np.concatenate(subtype_targets_all, axis=0)
    print(f"Inference done in {time.time() - t0:.1f}s.")

    if args.save_inference_dump:
        with open(save_dir / "inference_dump.pkl", "wb") as f:
            pickle.dump({
                "lineage_logits": lineage_logits,
                "lineage_targets": lineage_targets,
                "subtype_targets": subtype_targets,
                "subtype_logits_per_sample": subtype_logits_per_sample,
                "sample_paths": sample_paths,
                "lineages": list(LINEAGES),
            }, f)
        print(f"Saved inference dump: {save_dir / 'inference_dump.pkl'}")

    # ------------------------------------------------------------
    # Phase 2 — compute baseline-compatible metrics and write summary
    # ------------------------------------------------------------
    lineage_metrics = compute_lineage_metrics(lineage_logits, lineage_targets)
    subtype_metrics = compute_subtype_metrics(
        subtype_logits_per_sample, lineage_logits, lineage_targets, subtype_targets,
    )
    hierarchical = hierarchical_accuracy_result(
        lineage_logits, lineage_targets, subtype_logits_per_sample, subtype_targets,
    )

    print("\nEvaluation Results (stagewise)")
    print("------------------------------")
    print(f"Lineage macro F1: {lineage_metrics['macro_f1']:.4f}")
    print(f"Lineage balanced accuracy: {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"Lineage top-2 accuracy: {top_k_accuracy(lineage_logits, lineage_targets, k=2):.4f}")
    print(f"Subtyped hierarchical accuracy: {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"Hierarchical subset acc: lineage={hierarchical['lineage_acc']:.4f} subtype={hierarchical['subtype_acc']:.4f}")
    print(f"ECE: {expected_calibration_error(lineage_logits, lineage_targets):.4f}")

    # ---- Lineage confusion matrix ----
    fig = plot_confusion_matrix(lineage_targets, lineage_metrics["predictions"], LINEAGES,
                                title="Lineage confusion matrix")
    fig.savefig(save_dir / "confusion_lineage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved confusion_lineage.png")

    # ---- Per-lineage subtype confusion matrices ----
    for lin_idx, lin_name in enumerate(LINEAGES):
        lin_subtypes = SUBTYPE_MAP.get(lin_name, [])
        n_sub = len(lin_subtypes)
        if n_sub == 0:
            continue
        mask = lineage_targets == lin_idx
        if mask.sum() == 0:
            continue
        tgt_local = subtype_targets[mask]
        prd_local = []
        for sample_idx in np.where(mask)[0]:
            head_name = f"lineage_{lin_idx}"
            prd_local.append(int(np.argmax(subtype_logits_per_sample[sample_idx][head_name])))
        prd_local = np.array(prd_local)
        cm = sk_confusion_matrix(tgt_local, prd_local, labels=list(range(n_sub)))
        fig_sub, ax_sub = plt.subplots(figsize=(max(5, n_sub * 1.4), max(4, n_sub * 1.2)))
        im_sub = ax_sub.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig_sub.colorbar(im_sub, ax=ax_sub)
        ax_sub.set(
            xticks=np.arange(n_sub), yticks=np.arange(n_sub),
            xticklabels=lin_subtypes, yticklabels=lin_subtypes,
            ylabel="True label", xlabel="Predicted label",
            title=f"{lin_name} Subtype Confusion Matrix",
        )
        plt.setp(ax_sub.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_sub.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black")
        plt.tight_layout()
        fname = save_dir / f"confusion_subtype_{lin_name.lower()}.png"
        fig_sub.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig_sub)
        print(f"Saved {fname.name}")

    # ---- Reliability diagram ----
    rel_fig = plot_reliability_diagram(lineage_logits, lineage_targets)
    rel_fig.savefig(save_dir / "reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(rel_fig)
    print("Saved reliability_diagram.png")

    # ---- Metrics summary bar chart ----
    summary_metrics = {
        "Lineage\nMacro F1": lineage_metrics["macro_f1"],
        "Lineage\nBalanced Acc": lineage_metrics["balanced_accuracy"],
        "Lineage\nTop-2 Acc": lineage_metrics["top2_accuracy"],
        "Subtype\nMacro F1": subtype_metrics["macro_f1"],
        "Hierarchical\nAccuracy": hierarchical["hierarchical_accuracy"],
        "Lineage\nAcc": hierarchical["lineage_acc"],
        "Subtype\nAcc": hierarchical["subtype_acc"],
        "ECE": expected_calibration_error(lineage_logits, lineage_targets),
    }
    colors = ["#2196F3"] * 3 + ["#FF9800"] + ["#4CAF50"] * 3 + ["#E53935"]
    fig_sum, ax_sum = plt.subplots(figsize=(12, 5))
    bars = ax_sum.bar(list(summary_metrics.keys()), list(summary_metrics.values()),
                      color=colors, alpha=0.85, width=0.6, edgecolor="white")
    for bar, val in zip(bars, summary_metrics.values()):
        ax_sum.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_sum.set_ylim(0, 1.2)
    ax_sum.set_ylabel("Score")
    ax_sum.set_title(f"Evaluation Metrics Summary - STAGEWISE/{args.model.upper()}")
    ax_sum.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax_sum.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig_sum.savefig(save_dir / "metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig_sum)
    print("Saved metrics_summary.png")

    # ---- Subtype per-class bar chart ----
    n_cls = len(subtype_metrics["f1_per_class"])
    all_subtypes_flat = [s for lin in LINEAGES for s in SUBTYPE_MAP[lin]]
    cls_names = all_subtypes_flat[:n_cls] if n_cls <= len(all_subtypes_flat) else [f"Class {i}" for i in range(n_cls)]
    x = np.arange(n_cls); w = 0.25
    fig_sub2, ax_sub2 = plt.subplots(figsize=(max(9, n_cls * 1.4), 5))
    ax_sub2.bar(x - w, subtype_metrics["precision_per_class"], w, label="Precision", color="#42A5F5", alpha=0.85)
    ax_sub2.bar(x,     subtype_metrics["recall_per_class"],    w, label="Recall",    color="#66BB6A", alpha=0.85)
    ax_sub2.bar(x + w, subtype_metrics["f1_per_class"],        w, label="F1",        color="#FFA726", alpha=0.85)
    ax_sub2.set_xticks(x)
    ax_sub2.set_xticklabels(cls_names, rotation=30, ha="right", fontsize=9)
    ax_sub2.set_ylim(0, 1.2)
    ax_sub2.set_ylabel("Score")
    ax_sub2.set_title("Subtype Per-Class Metrics (Precision / Recall / F1)")
    ax_sub2.legend(); ax_sub2.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(subtype_metrics["support_per_class"]):
        ax_sub2.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                     transform=ax_sub2.get_xaxis_transform())
    plt.tight_layout()
    fig_sub2.savefig(save_dir / "subtype_per_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig_sub2)
    print("Saved subtype_per_class.png")

    # ---- Score-CAM on the L1 model (lineage-level explanations) ----
    print(f"\nGenerating Score-CAM for L1 ({len(images_for_cam)} images)...")
    if images_for_cam:
        try:
            cam_model = _CAMAdapter(l1_model).to(DEVICE).eval()
            target_layer = select_target_layer(cam_model, args.model)
            scorecam = ScoreCAM(cam_model, target_layer)
            saved = 0
            for idx in range(min(args.cam_count, len(images_for_cam))):
                try:
                    cam_map, target_class = scorecam(images_for_cam[idx].unsqueeze(0).to(DEVICE))
                    raw_path = sample_paths[idx]
                    overlay = overlay_cam_on_image(raw_path, cam_map)
                    orig = Image.open(raw_path).convert("RGB").resize(
                        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
                    )
                    combined = Image.new("RGB", (orig.width * 2 + 10, orig.height), (255, 255, 255))
                    combined.paste(orig, (0, 0))
                    combined.paste(overlay, (orig.width + 10, 0))
                    fname = cam_dir / f"scorecam_{args.model}_{idx + 1}_{LINEAGES[target_class]}.png"
                    combined.save(fname)
                    saved += 1
                except Exception as cam_err:
                    print(f"  CAM {idx + 1} failed: {cam_err}")
            scorecam.release()
            print(f"Score-CAM done: {saved} images in {cam_dir}")
        except Exception as setup_err:
            print(f"  ScoreCAM setup failed: {setup_err}")
    else:
        print("  No images collected for CAM, skipping.")

    # ---- evaluation_summary.txt (field names match baseline exactly) ----
    summary_path = save_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("Lineage metrics:\n")
        for key, value in lineage_metrics.items():
            if key in ("confusion_matrix", "predictions"):
                continue
            fp.write(f"{key}: {value}\n")
        fp.write("\nSubtype metrics:\n")
        for key, value in subtype_metrics.items():
            fp.write(f"{key}: {value}\n")
        fp.write("\nHierarchical metrics:\n")
        for key, value in hierarchical.items():
            fp.write(f"{key}: {value}\n")
    print(f"Saved {summary_path}")

    # ------------------------------------------------------------
    # Optional — flat 14-class evaluation as a third comparison point.
    # ------------------------------------------------------------
    if args.include_flat:
        flat_ckpt = ckpt_dir / f"flat_{args.model}" / "best_checkpoint.pt"
        if not flat_ckpt.exists():
            print(f"--include-flat: flat model checkpoint not found at {flat_ckpt}; skipping.")
        else:
            flat_label_names = pd.read_csv(splits_dir / "label_map_flat.csv") \
                .sort_values("label")["class_name"].tolist()
            target_flat_order = [s for lin in LINEAGES for s in SUBTYPE_MAP[lin]]
            flat_perm = [flat_label_names.index(n) for n in target_flat_order]
            flat_model = _load_flat_classifier(flat_ckpt, args.model, num_classes=len(flat_label_names))

            print("\nRunning flat 14-class inference...")
            flat_logits = []
            flat_targets = []
            with torch.no_grad():
                cur = 0
                for images, lineage_targets_b, subtype_targets_b in loader:
                    images = images.to(DEVICE)
                    out = flat_model(images)["logits"].cpu().numpy()
                    flat_logits.append(out[:, flat_perm])
                    # Compute the 14-class target per row from (lineage, subtype_local).
                    # offsets in baseline-style flattening:
                    offsets = []
                    running = 0
                    for lin in LINEAGES:
                        offsets.append(running)
                        running += len(SUBTYPE_MAP[lin])
                    targets_flat = [
                        offsets[int(lineage_targets_b[i])] + int(subtype_targets_b[i])
                        for i in range(images.size(0))
                    ]
                    flat_targets.extend(targets_flat)
                    cur += images.size(0)
            flat_logits = np.concatenate(flat_logits, axis=0)
            flat_targets = np.array(flat_targets)
            flat_preds = flat_logits.argmax(axis=1)
            flat_acc = float((flat_preds == flat_targets).mean()) if len(flat_targets) else float("nan")
            with open(save_dir / "flat_evaluation_summary.txt", "w", encoding="utf-8") as fp:
                fp.write(f"Flat 14-class accuracy: {flat_acc:.4f}\n")
            print(f"Flat 14-class accuracy: {flat_acc:.4f} (written to flat_evaluation_summary.txt)")


if __name__ == "__main__":
    main()
