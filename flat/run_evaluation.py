"""CLI entry point for evaluating a flat 14-class checkpoint.

Usage:
    python flat/run_evaluation.py \\
        --weights saved_models/flat/vit_b128/best_checkpoint.pt \\
        --save-dir results/flat/vit_b128 \\
        [--model auto|vit|resnet] [--head auto|linear|mlp]
"""
import argparse
import re
import sys
import time
from pathlib import Path

# Path bootstrapping. Flat must take precedence over baseline (mirrors run_train.py).
_HERE = Path(__file__).resolve().parent
_BASELINE = (_HERE.parent / "baseline").resolve()
_b = str(_BASELINE)
if _b not in sys.path:
    sys.path.insert(0, _b)
_h = str(_HERE)
sys.path = [p for p in sys.path if Path(p).resolve() != _HERE]
sys.path.insert(0, _h)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)

import config  # noqa: E402  (flat/config.py)
from data_utils import build_flat_loaders  # noqa: E402
from models import create_flat_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a flat 14-class cell classifier.")
    p.add_argument("--model", choices=["auto", "vit", "resnet"], default="auto")
    p.add_argument("--head", choices=["auto", "linear", "mlp"], default="auto")
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--metadata-dir", type=str, default=None)
    p.add_argument("--save-dir", type=str, default=None)
    return p.parse_args()


def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for k in ("model_state", "state_dict", "model"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k]
    return payload


def _infer_model(state_dict):
    keys = state_dict.keys() if isinstance(state_dict, dict) else []
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder") for k in keys):
        return "vit"
    return "resnet"


def _infer_head(state_dict):
    if not isinstance(state_dict, dict):
        return "linear"
    for key in state_dict:
        if re.match(r"^classifier\.0\.weight$", key):
            return "mlp"
    return "linear"


def _plot_confusion_matrix(cm, labels, output_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), max(7, len(labels) * 0.6)))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_bars(precision, recall, f1, supports, labels, output_path: Path):
    n = len(labels)
    x = np.arange(n)
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(10, n * 0.9), 5))
    ax.bar(x - w, precision, w, label="Precision", color="#42A5F5", alpha=0.85)
    ax.bar(x,     recall,    w, label="Recall",    color="#66BB6A", alpha=0.85)
    ax.bar(x + w, f1,        w, label="F1",        color="#FFA726", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title("Flat 14-class per-class metrics (Precision / Recall / F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(supports):
        ax.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform())
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    start = time.time()

    output_dir = Path(args.save_dir) if args.save_dir else config.PLOT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    payload = torch.load(weights_path, map_location=config.DEVICE)
    state_dict = _extract_state_dict(payload)

    inferred_model = _infer_model(state_dict)
    inferred_head = _infer_head(state_dict)
    resolved_model = inferred_model if args.model == "auto" else args.model
    resolved_head = inferred_head if args.head == "auto" else args.head

    print(f"Evaluating flat model={resolved_model}, head={resolved_head}, weights={weights_path}",
          flush=True)

    _, val_loader, _ = build_flat_loaders(
        batch_size=args.batch_size,
        build_train_loader=False,
        split_mode=args.split_mode,
        split_options={
            "tile_size":    args.spatial_tile_size,
            "metadata_dir": Path(args.metadata_dir) if args.metadata_dir else None,
        },
    )
    print(f"Val batches: {len(val_loader)}", flush=True)

    model = create_flat_model(
        resolved_model,
        num_classes=config.FLAT_NUM_CLASSES,
        mlp_head=(resolved_head == "mlp"),
    ).to(config.DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded onto {config.DEVICE}", flush=True)

    # Inference loop
    all_preds, all_targets = [], []
    with torch.no_grad():
        for step, (images, labels) in enumerate(val_loader, start=1):
            images = images.to(config.DEVICE)
            logits = model(images)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.tolist())
            if step % 25 == 0 or step == len(val_loader):
                print(f"  eval batch {step}/{len(val_loader)} | elapsed={time.time()-start:.1f}s",
                      flush=True)

    targets = np.array(all_targets)
    preds = np.array(all_preds)

    labels_list = list(range(config.FLAT_NUM_CLASSES))
    macro_f1 = f1_score(targets, preds, labels=labels_list, average="macro", zero_division=0)
    weighted_f1 = f1_score(targets, preds, labels=labels_list, average="weighted", zero_division=0)
    accuracy = accuracy_score(targets, preds)
    precision_per = precision_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    recall_per = recall_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    f1_per = f1_score(targets, preds, labels=labels_list, average=None, zero_division=0)
    supports = [int((targets == c).sum()) for c in labels_list]

    print("\nFlat 14-class evaluation results")
    print("--------------------------------")
    print(f"Accuracy      : {accuracy:.4f}")
    print(f"Macro F1      : {macro_f1:.4f}")
    print(f"Weighted F1   : {weighted_f1:.4f}")
    print()
    print(f"{'Class':<25s}  {'support':>8s}  {'P':>6s}  {'R':>6s}  {'F1':>6s}")
    for c, name in enumerate(config.FLAT_CLASS_NAMES):
        print(f"{name:<25s}  {supports[c]:>8d}  "
              f"{precision_per[c]:>6.3f}  {recall_per[c]:>6.3f}  {f1_per[c]:>6.3f}")

    # Confusion matrix
    cm = sk_confusion_matrix(targets, preds, labels=labels_list)
    _plot_confusion_matrix(cm, config.FLAT_CLASS_NAMES, output_dir / "confusion_flat.png",
                           title=f"Flat 14-class confusion matrix ({resolved_model})")
    print(f"\nSaved {output_dir / 'confusion_flat.png'}", flush=True)

    # Per-class bar chart
    _plot_per_class_bars(precision_per, recall_per, f1_per, supports, config.FLAT_CLASS_NAMES,
                        output_dir / "per_class_metrics_flat.png")
    print(f"Saved {output_dir / 'per_class_metrics_flat.png'}", flush=True)

    # Summary text
    summary_path = output_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write("Flat 14-class evaluation\n")
        fp.write(f"weights: {weights_path}\n")
        fp.write(f"model: {resolved_model}, head: {resolved_head}\n\n")
        fp.write("Aggregate metrics:\n")
        fp.write(f"accuracy: {accuracy}\n")
        fp.write(f"macro_f1: {macro_f1}\n")
        fp.write(f"weighted_f1: {weighted_f1}\n\n")
        fp.write("Per-class metrics:\n")
        fp.write("class_name,support,precision,recall,f1\n")
        for c, name in enumerate(config.FLAT_CLASS_NAMES):
            fp.write(f"{name},{supports[c]},{precision_per[c]},{recall_per[c]},{f1_per[c]}\n")
        fp.write("\nConfusion matrix (rows=true, cols=predicted):\n")
        fp.write("," + ",".join(config.FLAT_CLASS_NAMES) + "\n")
        for i, name in enumerate(config.FLAT_CLASS_NAMES):
            fp.write(name + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")
    print(f"Saved {summary_path}", flush=True)
    print(f"\nEvaluation finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
