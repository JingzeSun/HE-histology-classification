import torch

from pipeline.lib import config


def hierarchical_accuracy(outputs, lineage_targets, subtype_targets):
    lineage_preds = outputs["lineage"].argmax(dim=1)
    lineage_correct = (lineage_preds == lineage_targets).sum().item()

    subtype_preds = torch.zeros_like(subtype_targets)
    for lineage_idx, lineage_name in enumerate(config.LINEAGES):
        mask = lineage_preds == lineage_idx
        if mask.any():
            head_name = f"lineage_{lineage_idx}"
            subtype_preds[mask] = outputs["subtype_logits"][head_name][mask].argmax(dim=1)

    subtype_correct = (subtype_preds == subtype_targets).sum().item()
    return {
        "lineage_correct": lineage_correct,
        "subtype_correct": subtype_correct,
    }
