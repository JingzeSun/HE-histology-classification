"""Temperature scaling for the lineage head (Step 2).

Lineage logits passed through `softmax(logits / T)` with a single scalar T
fitted on a held-out (val) split by minimising NLL. Improves calibration
without changing argmax — i.e., does not touch lineage hard-routing
predictions but does change the probability magnitudes that soft routing
multiplies onto subtype probs.

Usage (offline, in run_evaluation.py main):

    T = fit_temperature(val_lineage_logits, val_lineage_targets)
    # then pass T as `lineage_temperature=T` to compute_subtype_metrics /
    # hierarchical_accuracy_result.
"""
import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    max_iter: int = 100,
    lr: float = 0.05,
) -> float:
    """Fit scalar temperature T (>0) by minimising NLL of softmax(logits / T).

    Uses LBFGS on a single parameter; converges in <50 iters. T is constrained
    to be positive via parametrising on log-space.

    Args
    ----
    val_logits   : (N, C) numpy array of un-scaled logits (float32/64)
    val_targets  : (N,)   numpy array of integer class targets in [0, C)

    Returns
    -------
    float — fitted temperature (typically 0.5-3.0 for over/under-confident heads).
    """
    if val_logits.ndim != 2 or val_targets.ndim != 1:
        raise ValueError(
            f"Expected logits (N, C) and targets (N,); got "
            f"logits.shape={val_logits.shape}, targets.shape={val_targets.shape}"
        )
    if len(val_logits) != len(val_targets):
        raise ValueError(
            f"logits and targets must have same N; got {len(val_logits)} vs {len(val_targets)}"
        )

    logits = torch.as_tensor(val_logits, dtype=torch.float64)
    targets = torch.as_tensor(val_targets, dtype=torch.long)

    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_T], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        T = log_T.exp()
        loss = F.cross_entropy(logits / T, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(log_T.exp().item())
    return max(fitted, 1e-3)
