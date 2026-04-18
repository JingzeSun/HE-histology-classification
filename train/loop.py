import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import config
from train.metrics import hierarchical_accuracy


def _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts, subtype_weight=1.0):
    # Level 1: Classify lineage
    lineage_loss = F.cross_entropy(outputs["lineage"], lineage_targets)
    subtype_loss = 0.0

    # Level 2: Use GROUND TRUTH lineage for training (teacher forcing)
    # This ensures subtype targets are valid for the selected head
    for lineage_idx in range(len(subtype_counts)):
        mask = lineage_targets == lineage_idx
        if mask.sum() == 0:
            continue

        head_name = f"lineage_{lineage_idx}"
        logits = outputs["subtype_logits"][head_name][mask]
        target = subtype_targets[mask]
        subtype_loss = subtype_loss + F.cross_entropy(logits, target)

    return lineage_loss + subtype_weight * subtype_loss


def _build_scheduler(optimizer, train_loader, epochs, warmup_ratio):
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_checkpoint(checkpoint_dir: Path, model, optimizer, scheduler, epoch, history, best_loss, prefix="checkpoint"):
    print(f"Saving checkpoint for epoch {epoch} to {checkpoint_dir}...", flush=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "best_loss": best_loss,
    }
    path_epoch = checkpoint_dir / f"{prefix}_epoch{epoch}.pt"
    torch.save(checkpoint, path_epoch)
    torch.save(checkpoint, checkpoint_dir / "last_checkpoint.pt")
    print(f"Saved checkpoint {path_epoch}", flush=True)
    return path_epoch


def _resolve_checkpoint_path(checkpoint_path: Path) -> Path:
    if checkpoint_path.exists():
        return checkpoint_path

    alt_names = [
        checkpoint_path.name.replace("checkpoint_epoch_", "checkpoint_epoch"),
        checkpoint_path.name.replace("checkpoint_epoch", "checkpoint_epoch_"),
        checkpoint_path.name.replace("checkpoint-epoch", "checkpoint_epoch"),
        checkpoint_path.name.replace("checkpoint_epoch", "checkpoint-epoch"),
    ]
    for alt_name in alt_names:
        alt_path = checkpoint_path.with_name(alt_name)
        if alt_path.exists():
            return alt_path

    if checkpoint_path.is_dir():
        candidates = sorted(checkpoint_path.glob("*.pt"))
        if candidates:
            return candidates[-1]

    parent = checkpoint_path.parent
    if parent.exists():
        stem = checkpoint_path.stem
        candidates = sorted(parent.glob(f"*{stem}*.pt"))
        if candidates:
            return candidates[-1]

    available = []
    if parent.exists():
        available = [p.name for p in parent.glob("*.pt")]

    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}. "
        f"Existing .pt files in {parent}: {available}"
    )


def _load_checkpoint(checkpoint_path: Path, model, optimizer, scheduler):
    checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    return checkpoint


def train_epoch(model, loader, optimizer, scheduler, device, subtype_counts, subtype_weight=1.0):
    print("Starting train_epoch...", flush=True)
    model.train()
    running_loss = 0.0
    start_time = time.time()

    for step, (images, lineage_targets, subtype_targets) in enumerate(loader, start=1):
        images = images.to(device)
        lineage_targets = lineage_targets.to(device)
        subtype_targets = subtype_targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts, subtype_weight)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)
        if step % 10 == 0 or step == len(loader):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time
            print(f"  batch {step}/{len(loader)} | loss={loss.item():.4f} | lr={lr:.2e} | elapsed={elapsed:.1f}s", flush=True)

    total_time = time.time() - start_time
    print(f"Finished train_epoch in {total_time:.1f}s", flush=True)
    return running_loss / len(loader.dataset)


def eval_epoch(model, loader, device, subtype_counts):
    print("Starting eval_epoch...", flush=True)
    model.eval()
    running_loss = 0.0
    lineage_correct = 0
    subtype_correct = 0
    start_time = time.time()

    with torch.no_grad():
        for images, lineage_targets, subtype_targets in loader:
            images = images.to(device)
            lineage_targets = lineage_targets.to(device)
            subtype_targets = subtype_targets.to(device)

            outputs = model(images)
            loss = _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts)
            running_loss += loss.item() * images.size(0)

            batch_results = hierarchical_accuracy(outputs, lineage_targets, subtype_targets)
            lineage_correct += batch_results["lineage_correct"]
            subtype_correct += batch_results["subtype_correct"]

    total = len(loader.dataset)
    total_time = time.time() - start_time
    print(f"Finished eval_epoch in {total_time:.1f}s", flush=True)
    return {
        "loss": running_loss / total,
        "lineage_acc": lineage_correct / total,
        "subtype_acc": subtype_correct / total,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=10,
    lr=2e-4,
    warmup_ratio=0.1,
    checkpoint_dir=None,
    resume_path=None,
    subtype_counts=None,
):
    checkpoint_dir = Path(checkpoint_dir or config.MODEL_ROOT)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    subtype_counts = subtype_counts or [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    scheduler = _build_scheduler(optimizer, train_loader, epochs, warmup_ratio)

    history = []
    best_loss = float("inf")
    start_epoch = 1

    if resume_path is not None:
        checkpoint = _load_checkpoint(resume_path, model, optimizer, scheduler)
        history = checkpoint.get("history", [])
        best_loss = checkpoint.get("best_loss", best_loss)
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, subtype_counts)
        val_metrics = eval_epoch(model, val_loader, device, subtype_counts)
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"lineage_acc={val_metrics['lineage_acc']:.4f} | "
            f"subtype_acc={val_metrics['subtype_acc']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({"epoch": epoch, **val_metrics, "train_loss": train_loss})
        print(f"Saving checkpoint for epoch {epoch}...", flush=True)
        saved_path = _save_checkpoint(checkpoint_dir, model, optimizer, scheduler, epoch, history, best_loss, prefix="checkpoint")
        print(f"Checkpoint saved: {saved_path}", flush=True)

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_path = checkpoint_dir / "best_checkpoint.pt"
            print(f"Saving best checkpoint to {best_path}", flush=True)
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
                "best_loss": best_loss,
            }, best_path)
            print(f"Best checkpoint saved: {best_path}", flush=True)

    return model, history


def evaluate_model(model, loader, device, subtype_counts=None):
    subtype_counts = subtype_counts or [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    return eval_epoch(model, loader, device, subtype_counts)
