"""Flat 13-class training loop. Single CE loss, AdamW + warmup-cosine.
"""
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import LambdaLR

from pipeline.flat import config


def _unpack_batch(batch, device):
    if len(batch) == 2:
        images, labels = batch
        return images.to(device), None, labels.to(device)
    images, spatial, labels = batch
    return images.to(device), spatial.to(device), labels.to(device)


def _build_scheduler(optimizer, train_loader, epochs, warmup_ratio):
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        # cosine decay from 1.0 down to 0
        import math
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _focal_ce(logits, targets, gamma=0.0, weight=None, label_smoothing=0.0):
    """Class-weighted focal cross-entropy. gamma=0.0 is plain CE."""
    if gamma <= 0.0:
        return F.cross_entropy(logits, targets, weight=weight,
                               label_smoothing=label_smoothing)
    ce = F.cross_entropy(logits, targets, weight=weight,
                         label_smoothing=label_smoothing, reduction='none')
    pt = torch.exp(-ce)
    return ((1.0 - pt) ** gamma * ce).mean()


def _evaluate(model, loader, device, class_weights=None, focal_gamma=0.0):
    model.eval()
    total_loss = 0.0
    n = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            images, spatial, labels = _unpack_batch(batch, device)
            logits = model(images, spatial=spatial)
            loss = _focal_ce(logits, labels, gamma=focal_gamma,
                             weight=class_weights)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    acc = sum(p == t for p, t in zip(all_preds, all_targets)) / max(1, len(all_preds))
    return {
        "loss": total_loss / max(1, n),
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def train_flat(
    model,
    train_loader,
    val_loader,
    *,
    device,
    epochs: int = 30,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.1,
    grad_clip_norm: float = 1.0,
    label_smoothing: float = 0.0,
    class_weights: torch.Tensor = None,
    focal_gamma: float = 0.0,
    checkpoint_dir: Path = None,
    patience: int = 15,
    selection_metric: str = "macro_f1",
):
    """Train a flat classifier. Tracks best checkpoint by val metric."""
    if selection_metric not in {"macro_f1", "accuracy"}:
        raise ValueError("selection_metric must be 'macro_f1' or 'accuracy'")

    checkpoint_dir = Path(checkpoint_dir or config.MODEL_ROOT)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if class_weights is not None:
        class_weights = class_weights.to(device)

    # Differential LR: backbone gets less, head/projection more (mirror baseline pattern).
    param_groups = []
    if hasattr(model, "backbone"):
        param_groups.append({"params": model.backbone.parameters(),   "lr": lr * 0.1})
    if hasattr(model, "projection"):
        param_groups.append({"params": model.projection.parameters(), "lr": lr * 0.5})
    if hasattr(model, "classifier"):
        param_groups.append({"params": model.classifier.parameters(), "lr": lr})
    if not param_groups:
        param_groups = [{"params": list(model.parameters()), "lr": lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = _build_scheduler(optimizer, train_loader, epochs, warmup_ratio)

    best_score = -1.0
    best_path = checkpoint_dir / "best_checkpoint.pt"
    last_path = checkpoint_dir / "last_checkpoint.pt"
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        correct = 0
        t0 = time.time()
        for step, batch in enumerate(train_loader, start=1):
            images, spatial, labels = _unpack_batch(batch, device)

            optimizer.zero_grad()
            logits = model(images, spatial=spatial)
            loss = _focal_ce(
                logits, labels,
                gamma=focal_gamma,
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            scheduler.step()

            running += loss.item() * images.size(0)
            n_seen += images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()

            if step % 50 == 0 or step == len(train_loader):
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"  train batch {step}/{len(train_loader)} | "
                    f"loss={loss.item():.4f} | acc={correct/max(1,n_seen):.4f} | "
                    f"lr={lr_now:.2e} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        train_loss = running / max(1, n_seen)
        val_metrics = _evaluate(model, val_loader, device,
                                class_weights=class_weights, focal_gamma=focal_gamma)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | time={elapsed:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        # Save last
        torch.save({"epoch": epoch, "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "history": history,
                    "selection_metric": selection_metric,
                    "best_score": best_score,
                    "best_f1": max((h["macro_f1"] for h in history), default=-1.0)}, last_path)

        score = val_metrics[selection_metric]
        if score > best_score:
            best_score = score
            no_improve = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "history": history,
                        "selection_metric": selection_metric,
                        "best_score": best_score,
                        "best_f1": max((h["macro_f1"] for h in history), default=-1.0)}, best_path)
            print(
                f"  ✓ New best {selection_metric}={best_score:.4f} → saved {best_path}",
                flush=True,
            )
        else:
            no_improve += 1
            print(
                f"  No improvement {no_improve}/{patience} "
                f"(best_{selection_metric}={best_score:.4f})",
                flush=True,
            )
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

    return model, history
