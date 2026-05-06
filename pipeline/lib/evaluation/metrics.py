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


def hierarchical_flat_probs(
    subtype_logits_per_sample,
    lineage_logits: np.ndarray,
    lineage_temperature: float = 1.0,
    subtype_ood_class: bool = False,
) -> np.ndarray:
    """Build a 13-class probability table using soft lineage routing.

    For every sample and every lineage-specific subtype head:
        P(flat subtype) = P(lineage) * P(subtype | lineage)
    This avoids hard argmax routing throwing away the second-best lineage.

    Step 3: when subtype_ood_class is True, each subtype head outputs K+1 logits.
    The last column corresponds to "not this lineage" and is dropped before
    softmax-renormalising over the in-lineage K classes.
    """
    offsets, total_subtypes = _subtype_offsets()
    temperature = max(float(lineage_temperature), 1e-6)
    lineage_probs = softmax(lineage_logits / temperature)
    out = np.zeros((len(subtype_logits_per_sample), total_subtypes), dtype=np.float64)
    for i, sample_logits in enumerate(subtype_logits_per_sample):
        for lin_idx, lineage in enumerate(config.LINEAGES):
            head_name = f"lineage_{lin_idx}"
            head_arr = np.asarray(sample_logits[head_name])
            k = len(config.SUBTYPE_MAP[lineage])
            if subtype_ood_class:
                head_arr = head_arr[:k]  # drop the OOD column
            sub_probs = softmax(head_arr.reshape(1, -1))[0]
            start = offsets[lin_idx]
            out[i, start:start + k] = lineage_probs[i, lin_idx] * sub_probs
    row_sums = out.sum(axis=1, keepdims=True)
    return out / np.clip(row_sums, 1e-12, None)


def _global_to_lineage_local(global_preds: np.ndarray):
    offsets, total_subtypes = _subtype_offsets()
    lineage_preds = np.zeros_like(global_preds)
    subtype_preds = np.zeros_like(global_preds)
    for lin_idx, lineage in enumerate(config.LINEAGES):
        start = offsets[lin_idx]
        end = start + len(config.SUBTYPE_MAP[lineage])
        mask = (global_preds >= start) & (global_preds < end)
        lineage_preds[mask] = lin_idx
        subtype_preds[mask] = global_preds[mask] - start
    return lineage_preds, subtype_preds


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
    routing: str = "hard",
    flat_logits: np.ndarray | None = None,
    flat_blend_weight: float = 0.0,
    lineage_temperature: float = 1.0,
    subtype_ood_class: bool = False,
    spatial_late_logits: np.ndarray | None = None,
    spatial_blend_alpha: float = 0.0,
):
    offsets, total_subtypes = _subtype_offsets()

    global_targets = np.array([
        offsets[int(lineage_target)] + int(subtype_target_local)
        for lineage_target, subtype_target_local in zip(lineage_targets, subtype_targets_local)
    ])

    if routing == "soft":
        probs = hierarchical_flat_probs(
            subtype_logits_per_sample,
            lineage_logits,
            lineage_temperature=lineage_temperature,
            subtype_ood_class=subtype_ood_class,
        )
        if flat_logits is not None and flat_blend_weight > 0.0:
            flat_probs = softmax(flat_logits)
            blend = float(np.clip(flat_blend_weight, 0.0, 1.0))
            probs = (1.0 - blend) * probs + blend * flat_probs
        # Step 5: blend in spatial-only late head probs.
        if spatial_late_logits is not None and spatial_blend_alpha > 0.0:
            sp_probs = softmax(spatial_late_logits)
            alpha = float(np.clip(spatial_blend_alpha, 0.0, 1.0))
            probs = (1.0 - alpha) * probs + alpha * sp_probs
        global_preds = probs.argmax(axis=1)
    else:
        global_preds = []
        for lin_idx, (sample_logits, lineage_logit) in enumerate(
            zip(subtype_logits_per_sample, lineage_logits)
        ):
            lineage_pred = int(np.argmax(lineage_logit))
            head_name = f"lineage_{lineage_pred}"
            head_arr = np.asarray(sample_logits[head_name])
            if subtype_ood_class:
                head_arr = head_arr[: len(config.SUBTYPE_MAP[config.LINEAGES[lineage_pred]])]
            subtype_pred_local = int(np.argmax(head_arr))
            global_preds.append(offsets[lineage_pred] + subtype_pred_local)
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

def hierarchical_accuracy_result(
    lineage_logits: np.ndarray,
    lineage_targets: np.ndarray,
    subtype_logits_per_sample,
    subtype_targets: np.ndarray,
    routing: str = "hard",
    flat_logits: np.ndarray | None = None,
    flat_blend_weight: float = 0.0,
    lineage_temperature: float = 1.0,
    subtype_ood_class: bool = False,
    spatial_late_logits: np.ndarray | None = None,
    spatial_blend_alpha: float = 0.0,
):
    # Level 1: Predict lineage
    if routing == "soft":
        flat_probs = hierarchical_flat_probs(
            subtype_logits_per_sample,
            lineage_logits,
            lineage_temperature=lineage_temperature,
            subtype_ood_class=subtype_ood_class,
        )
        if flat_logits is not None and flat_blend_weight > 0.0:
            blend = float(np.clip(flat_blend_weight, 0.0, 1.0))
            flat_probs = (1.0 - blend) * flat_probs + blend * softmax(flat_logits)
        if spatial_late_logits is not None and spatial_blend_alpha > 0.0:
            alpha = float(np.clip(spatial_blend_alpha, 0.0, 1.0))
            flat_probs = (1.0 - alpha) * flat_probs + alpha * softmax(spatial_late_logits)
        global_preds = flat_probs.argmax(axis=1)
        lineage_preds, subtype_preds = _global_to_lineage_local(global_preds)
    else:
        lineage_preds = np.argmax(lineage_logits, axis=1)
        # Level 2: Use PREDICTED lineage to select subtype head (true two-level classification)
        subtype_preds = []
        for sample_logits, lineage_pred in zip(subtype_logits_per_sample, lineage_preds):
            head_name = f"lineage_{int(lineage_pred)}"
            head_arr = np.asarray(sample_logits[head_name])
            if subtype_ood_class:
                head_arr = head_arr[: len(config.SUBTYPE_MAP[config.LINEAGES[int(lineage_pred)]])]
            subtype_preds.append(int(np.argmax(head_arr)))
        subtype_preds = np.array(subtype_preds)
    lineage_correct = int((lineage_preds == lineage_targets).sum())
    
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
