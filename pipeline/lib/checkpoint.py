import pickle
from pathlib import Path

import torch


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

def save_last_checkpoint(checkpoint_dir: Path, model, optimizer, scheduler, epoch, history, best_loss, best_score, best_criterion):
    print(f"Saving last checkpoint for epoch {epoch} to {checkpoint_dir}...", flush=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "best_loss": best_loss,
        "best_score": best_score,
        "best_criterion": best_criterion,
    }
    path_last = checkpoint_dir / "last_checkpoint.pt"
    torch.save(checkpoint, path_last)
    print(f"Saved checkpoint {path_last}", flush=True)
    return path_last


# ------------------------------------------------------------
# Path Resolution
# ------------------------------------------------------------

def resolve_checkpoint_path(checkpoint_path: Path) -> Path:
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


def build_fallback_checkpoint_candidates(checkpoint_path: Path):
    """Build fallback checkpoint candidates in most-recent-first order."""
    candidates = []
    seen = set()

    def _add(path: Path):
        key = str(path)
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    _add(checkpoint_path)

    parent = checkpoint_path.parent
    if parent.exists():
        epoch_ckpts = sorted(parent.glob("checkpoint_epoch*.pt"), reverse=True)
        for p in epoch_ckpts:
            _add(p)

        _add(parent / "best_checkpoint.pt")
        _add(parent / "last_checkpoint.pt")

        for p in sorted(parent.glob("*.pt"), reverse=True):
            _add(p)

    return [p for p in candidates if p.exists()]


# ------------------------------------------------------------
# Load (with fallback)
# ------------------------------------------------------------

def load_checkpoint(checkpoint_path: Path, model, optimizer, scheduler):
    resolved_path = resolve_checkpoint_path(checkpoint_path)
    candidates = build_fallback_checkpoint_candidates(resolved_path)

    last_error = None
    for candidate in candidates:
        try:
            checkpoint = torch.load(candidate, map_location="cpu")
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            if candidate != checkpoint_path:
                print(f"Resume fallback used checkpoint: {candidate}", flush=True)
            return checkpoint
        except (RuntimeError, EOFError, pickle.UnpicklingError, KeyError) as exc:
            print(f"Skipping invalid checkpoint {candidate}: {exc}", flush=True)
            last_error = exc

    raise RuntimeError(
        f"Failed to load any valid checkpoint near {checkpoint_path}. "
        f"Tried: {[str(p) for p in candidates]}"
    ) from last_error
