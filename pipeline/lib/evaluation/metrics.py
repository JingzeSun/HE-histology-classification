import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from pipeline.lib import config


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def _subtype_offsets():
    offsets = []
    running = 0
    for lineage in config.LINEAGES:
        offsets.append(running)
        running += len(config.SUBTYPE_MAP[lineage])
    return offsets, running


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


# ------------------------------------------------------------
# Lineage Metrics
# ------------------------------------------------------------

def compute_lineage_metrics(logits: np.ndarray, targets: np.ndarray):
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    macro_f1 = f1_score(targets, preds, average="macro")
    balanced = balanced_accuracy_score(targets, preds)
    num_classes = logits.shape[1]
    top2 = top_k_accuracy_score(targets, probs, k=2, labels=list(range(num_classes)))

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced,
        "top2_accuracy": top2,
        "predictions": preds,
        "confusion_matrix": confusion_matrix(targets, preds),
    }


# ------------------------------------------------------------
# Subtype Metrics
# ------------------------------------------------------------

def compute_subtype_metrics(
    subtype_logits_per_sample,
    lineage_logits: np.ndarray,
    lineage_targets: np.ndarray,
    subtype_targets_local: np.ndarray,
):
    offsets, total_subtypes = _subtype_offsets()

    global_targets = []
    global_preds = []
    for sample_logits, lineage_logit, lineage_target, subtype_target_local in zip(
        subtype_logits_per_sample,
        lineage_logits,
        lineage_targets,
        subtype_targets_local,
    ):
        lineage_pred = int(np.argmax(lineage_logit))
        head_name = f"lineage_{lineage_pred}"
        subtype_pred_local = int(np.argmax(sample_logits[head_name]))

        global_target = offsets[int(lineage_target)] + int(subtype_target_local)
        global_pred = offsets[lineage_pred] + subtype_pred_local
        global_targets.append(global_target)
        global_preds.append(global_pred)

    global_targets = np.array(global_targets)
    global_preds = np.array(global_preds)

    macro_f1 = f1_score(global_targets, global_preds, average="macro", zero_division=0)
    labels = list(range(total_subtypes))
    precision, recall, f1, support = precision_recall_fscore_support(
        global_targets,
        global_preds,
        labels=labels,
        average=None,
        zero_division=0,
    )

    return {
        "macro_f1": macro_f1,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "predictions": global_preds,
    }


# ------------------------------------------------------------
# Hierarchical Accuracy
# ------------------------------------------------------------

def hierarchical_accuracy_result(lineage_logits: np.ndarray, lineage_targets: np.ndarray, subtype_logits_per_sample, subtype_targets: np.ndarray):
    # Level 1: Predict lineage
    lineage_preds = np.argmax(lineage_logits, axis=1)
    lineage_correct = int((lineage_preds == lineage_targets).sum())
    
    # Level 2: Use PREDICTED lineage to select subtype head (true two-level classification)
    subtype_preds = []
    for sample_logits, lineage_pred in zip(subtype_logits_per_sample, lineage_preds):
        head_name = f"lineage_{int(lineage_pred)}"
        subtype_preds.append(int(np.argmax(sample_logits[head_name])))
    subtype_preds = np.array(subtype_preds)
    
    # Hierarchical: both levels must be correct
    hierarchical_correct = int(((lineage_preds == lineage_targets) & (subtype_preds == subtype_targets)).sum())
    subtype_correct = int((subtype_preds == subtype_targets).sum())
    total = len(lineage_targets)
    
    return {
        "lineage_acc": lineage_correct / total,
        "subtype_acc": subtype_correct / total,
        "hierarchical_accuracy": hierarchical_correct / total,
    }


# ------------------------------------------------------------
# Calibration & Top-K
# ------------------------------------------------------------

def expected_calibration_error(logits: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    probs = softmax(logits)
    confidences = probs.max(axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() > 0:
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / len(targets)) * abs(bin_conf - bin_acc)
    return float(ece)


def top_k_accuracy(logits: np.ndarray, targets: np.ndarray, k: int = 2) -> float:
    probs = softmax(logits)
    num_classes = logits.shape[1]
    return float(top_k_accuracy_score(targets, probs, k=k, labels=list(range(num_classes))))
