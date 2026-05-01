import torch
import torch.nn.functional as F


def classification_loss(logits, targets, weight=None, label_smoothing=0.0, focal_gamma=0.0):
    if focal_gamma <= 0.0:
        return F.cross_entropy(
            logits,
            targets,
            weight=weight,
            label_smoothing=label_smoothing,
        )

    ce = F.cross_entropy(
        logits,
        targets,
        weight=weight,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    pt = torch.exp(-ce)
    focal = ((1.0 - pt) ** focal_gamma) * ce
    return focal.mean()
