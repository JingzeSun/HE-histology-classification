import torch

from pipeline.lib import config


def hierarchical_accuracy(outputs, lineage_targets, subtype_targets,
                          subtype_counts=None, subtype_ood_class=False):
    lineage_preds = outputs["lineage"].argmax(dim=1)
    lineage_correct_mask = lineage_preds == lineage_targets
    lineage_correct = lineage_correct_mask.sum().item()

    subtype_preds = torch.zeros_like(subtype_targets)
    for lineage_idx, _ in enumerate(config.LINEAGES):
        mask = lineage_preds == lineage_idx
        if mask.any():
            head_name = f"lineage_{lineage_idx}"
            head_logits = outputs["subtype_logits"][head_name][mask]
            # Step 3: drop the OOD column when computing argmax over in-lineage classes only.
            if subtype_ood_class and subtype_counts is not None:
                head_logits = head_logits[:, : subtype_counts[lineage_idx]]
            subtype_preds[mask] = head_logits.argmax(dim=1)

    subtype_match_mask = subtype_preds == subtype_targets
    subtype_correct = subtype_match_mask.sum().item()
    # Hierarchical correct: BOTH lineage AND (subtype-from-correct-lineage) match.
    # Mathematically equivalent to (lineage_correct AND subtype_match) because
    # when lineage is wrong, lineage_correct_mask kills that sample regardless
    # of whether subtype_match accidentally aligns via local-index collision.
    hier_correct = (lineage_correct_mask & subtype_match_mask).sum().item()
    return {
        "lineage_correct": lineage_correct,
        "subtype_correct": subtype_correct,
        "hier_correct": hier_correct,
    }
