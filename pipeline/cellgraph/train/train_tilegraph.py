"""M5 trainer — tile-graph + masked cell SSL + EMA.

Differences vs train_singlecell.py:
- Graph batches: each "sample" in the loader is already a tile (variable
  number of cells). DataLoader batch_size = number of tiles per step.
- Masked Cell SSL aux loss: a fraction of cells get their pre-graph
  embedding replaced by a learnable [MASK] token before the graph layer.
  After the graph, we regress the masked cell's predicted embedding back
  to its un-masked pre-graph embedding (cosine similarity loss). This is
  CellPLM's core SSL objective and is free supervision (no labels).
- EMA: maintain a deep-copied EMA of the full model with decay=0.999.
  Best checkpoint saves both raw and EMA states so eval can switch.

Loss (per batch):
    L = focal_subtype + 0.3 * ce_lineage + ssl_weight * cosine_ssl
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from pipeline.cellgraph.train.losses import (
    ClassBalancedFocalLoss,
    LineageAuxLoss,
    WeightedFocalLoss,
    flat_target_from_hierarchy,
)
from pipeline.cellgraph.train.train_singlecell import (
    amp_context,
    build_optimizer,
    class_counts_from_loader,
    load_into_uncompiled,
    resolve_amp_dtype,
    unwrap_state_dict,
)


# ------------------------------------------------------------
# EMA
# ------------------------------------------------------------

class ModelEMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.module = copy.deepcopy(model)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        esd = self.module.state_dict()
        for k, v in esd.items():
            mv = msd[k]
            if mv.dtype.is_floating_point:
                v.mul_(self.decay).add_(mv.detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(mv)


# ------------------------------------------------------------
# SSL helper
# ------------------------------------------------------------

def cosine_ssl_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - cos(pred, target) averaged over masked cells. Target is detached
    so the SSL signal does NOT push gradients back into the encoder via the
    pre-graph branch (only the post-graph predictor + graph weights learn)."""
    if not bool(mask.any()):
        return pred.new_zeros(())
    p = F.normalize(pred[mask], dim=-1)
    t = F.normalize(target[mask].detach(), dim=-1)
    return (1.0 - (p * t).sum(dim=-1)).mean()


# ------------------------------------------------------------
# Move + eval
# ------------------------------------------------------------

def _move_to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_tilegraph(model, loader, flat_offsets, device, total_classes: int = 13,
                       amp_dtype=None):
    model.eval()
    all_t, all_p = [], []
    all_lin_t, all_lin_p = [], []
    loss_total, n_total = 0.0, 0
    ce = nn.CrossEntropyLoss()
    for batch in loader:
        batch = _move_to_device(batch, device)
        if batch["lineage"].numel() == 0:
            continue
        with amp_context(amp_dtype):
            out = model(batch)
            flat = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
            loss = ce(out["subtype_logits"], flat)
        loss_total += float(loss) * batch["lineage"].size(0)
        n_total += batch["lineage"].size(0)
        all_p.extend(out["subtype_logits"].argmax(dim=-1).cpu().tolist())
        all_t.extend(flat.cpu().tolist())
        all_lin_p.extend(out["lineage_logits"].argmax(dim=-1).cpu().tolist())
        all_lin_t.extend(batch["lineage"].cpu().tolist())

    arr_t = np.asarray(all_t); arr_p = np.asarray(all_p)
    arr_lt = np.asarray(all_lin_t); arr_lp = np.asarray(all_lin_p)
    flat_acc = float((arr_t == arr_p).mean()) if len(arr_t) else 0.0
    lineage_acc = float((arr_lt == arr_lp).mean()) if len(arr_lt) else 0.0
    macro_f1 = float(f1_score(arr_t, arr_p, average="macro",
                              labels=list(range(total_classes)), zero_division=0))
    f1_per_class = f1_score(arr_t, arr_p, average=None,
                            labels=list(range(total_classes)), zero_division=0).tolist()
    return {
        "loss": loss_total / max(n_total, 1),
        "flat_acc": flat_acc,
        "lineage_acc": lineage_acc,
        "macro_f1": macro_f1,
        "minority_floor": float(min(f1_per_class)) if f1_per_class else 0.0,
        "f1_per_class": f1_per_class,
    }


# ------------------------------------------------------------
# Train loop
# ------------------------------------------------------------

def train_tilegraph(
    model: nn.Module,
    loaders: dict,
    *,
    flat_offsets,
    device,
    epochs: int = 30,
    lr_base: float = 2e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 2,
    grad_clip: float = 1.0,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
    lineage_aux_weight: float = 0.3,
    minority_weight: float = 0.3,
    patience: int = 8,
    min_epochs: int = 0,
    target_class_weight: Optional[torch.Tensor] = None,
    deferred_reweight_start: int = 1,
    deferred_reweight_ramp_epochs: int = 0,
    precision: str = "bf16",
    use_compile: bool = True,
    compile_mode: str = "reduce-overhead",
    # M5 specifics
    ssl_mask_ratio: float = 0.20,
    ssl_weight: float = 0.5,
    ssl_warmup_epochs: int = 3,        # SSL kicks in after subtype loss has stabilised
    ema_decay: float = 0.999,
    use_ema: bool = True,
    # IO
    checkpoint_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    log_every: int = 10,
):
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = loaders["train"], loaders["val"]

    if target_class_weight is None:
        print("Counting class frequencies for class-balanced loss ...", flush=True)
        flat_counts = class_counts_from_loader(train_loader, total_classes=13, flat_offsets=flat_offsets)
        print(f"  flat-13 counts: {flat_counts}", flush=True)
        subtype_loss = ClassBalancedFocalLoss(
            class_counts=flat_counts, beta=0.999, gamma=focal_gamma,
            label_smoothing=label_smoothing,
        ).to(device)
        use_explicit_weights = False
    else:
        print(f"Using explicit class weights (max={float(target_class_weight.max()):.2f}, "
              f"min={float(target_class_weight.min()):.2f}); "
              f"deferred reweight start={deferred_reweight_start}, "
              f"ramp={deferred_reweight_ramp_epochs} epochs", flush=True)
        subtype_loss = WeightedFocalLoss(
            target_class_weight=target_class_weight,
            gamma=focal_gamma, label_smoothing=label_smoothing,
        ).to(device)
        subtype_loss.set_alpha(0.0)
        use_explicit_weights = True
    lineage_loss = LineageAuxLoss(weight=lineage_aux_weight).to(device)

    optimizer = build_optimizer(model, lr_base=lr_base, weight_decay=weight_decay)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable / 1e6:.2f} M", flush=True)

    amp_dtype = resolve_amp_dtype(precision)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype is torch.float16 else None
    print(f"Precision: {precision} (autocast {'on' if amp_dtype is not None else 'off'}, "
          f"GradScaler {'on' if scaler is not None else 'off'})", flush=True)

    total_steps = epochs * max(len(train_loader), 1)
    warmup_steps = warmup_epochs * max(len(train_loader), 1)

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None
    if ema:
        print(f"EMA enabled (decay={ema_decay})", flush=True)

    best_score = -float("inf")
    best_state, best_ema_state = None, None
    history = []
    start_epoch = 1
    no_improve = 0
    min_epoch_floor = max(int(min_epochs),
                          int(warmup_epochs) + int(ssl_warmup_epochs) + 2)

    # Resume from last_checkpoint.pt if requested. Loads BEFORE compile.
    if resume_path is not None and Path(resume_path).exists():
        print(f"Resuming from {resume_path} ...", flush=True)
        ckpt = torch.load(resume_path, map_location=device)
        load_into_uncompiled(model, ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if ema is not None and "ema_state" in ckpt and ckpt["ema_state"] is not None:
            ema.module.load_state_dict(ckpt["ema_state"])
        history = ckpt.get("history", [])
        best_score = ckpt.get("best_score", best_score)
        no_improve = int(ckpt.get("no_improve", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"  resumed at epoch {start_epoch} (best_score={best_score:.4f}, "
              f"no_improve={no_improve})", flush=True)

    if use_compile and hasattr(torch, "compile"):
        print(f"Compiling model with mode={compile_mode!r} (first step will be slow) ...",
              flush=True)
        model = torch.compile(model, mode=compile_mode)

    for epoch in range(start_epoch, epochs + 1):
        # Deferred reweight ramp.
        if use_explicit_weights:
            if epoch < deferred_reweight_start:
                alpha = 0.0
            elif deferred_reweight_ramp_epochs <= 0:
                alpha = 1.0
            else:
                alpha = min(
                    1.0,
                    float(epoch - deferred_reweight_start + 1) / float(deferred_reweight_ramp_epochs),
                )
            subtype_loss.set_alpha(alpha)
            print(f"[reweight] epoch {epoch}: alpha={alpha:.2f}  "
                  f"(eff w max={float(subtype_loss.effective_w.max()):.2f})",
                  flush=True)

        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "main": 0.0, "lin": 0.0, "ssl": 0.0, "n": 0,
                   "correct": 0, "lin_correct": 0}
        ssl_active = epoch > ssl_warmup_epochs
        for step, batch in enumerate(train_loader, start=1):
            batch = _move_to_device(batch, device)
            if batch["lineage"].numel() == 0:
                continue
            optimizer.zero_grad(set_to_none=True)

            # Build SSL mask (bool, N).
            ssl_mask = None
            if ssl_active and ssl_mask_ratio > 0.0:
                ssl_mask = torch.rand(batch["lineage"].size(0), device=device) < ssl_mask_ratio

            with amp_context(amp_dtype):
                out = model(batch, ssl_mask=ssl_mask)
                flat = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
                loss_main = subtype_loss(out["subtype_logits"], flat)
                loss_lin = lineage_loss(out["lineage_logits"], batch["lineage"])
                loss_ssl = (
                    cosine_ssl_loss(out["ssl_pred"], out["embedding_pre_graph"], ssl_mask)
                    if ssl_mask is not None
                    else loss_main.new_zeros(())
                )
                loss = loss_main + loss_lin + ssl_weight * loss_ssl
            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()
            if ema:
                ema.update(model._orig_mod if hasattr(model, "_orig_mod") else model)

            n = batch["lineage"].size(0)
            with torch.no_grad():
                pred_flat = out["subtype_logits"].argmax(dim=-1)
                pred_lin = out["lineage_logits"].argmax(dim=-1)
                running["correct"] += int((pred_flat == flat).sum())
                running["lin_correct"] += int((pred_lin == batch["lineage"]).sum())
            running["loss"] += float(loss) * n
            running["main"] += float(loss_main) * n
            running["lin"]  += float(loss_lin) * n
            running["ssl"]  += float(loss_ssl) * n
            running["n"] += n
            if step % log_every == 0 or step == len(train_loader):
                lr_now = optimizer.param_groups[0]["lr"]
                acc = 100.0 * running["correct"] / max(running["n"], 1)
                lin_acc = 100.0 * running["lin_correct"] / max(running["n"], 1)
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"| loss={loss.item():.4f} "
                    f"(main={float(loss_main):.4f} lin={float(loss_lin):.4f} ssl={float(loss_ssl):.4f}) "
                    f"| acc={acc:.1f}% lin_acc={lin_acc:.1f}% "
                    f"| lr={lr_now:.2e} "
                    f"| {(running['n']/(time.time()-t0)):.1f} cells/s",
                    flush=True,
                )

        train_loss = running["loss"] / max(running["n"], 1)
        train_acc = 100.0 * running["correct"] / max(running["n"], 1)
        train_lin_acc = 100.0 * running["lin_correct"] / max(running["n"], 1)
        eval_model = ema.module if ema else model
        val_metrics = evaluate_tilegraph(eval_model, val_loader, flat_offsets, device,
                                         amp_dtype=amp_dtype)
        score = val_metrics["macro_f1"] + minority_weight * val_metrics["minority_floor"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_main": running["main"] / max(running["n"], 1),
            "train_lin":  running["lin"]  / max(running["n"], 1),
            "train_ssl":  running["ssl"]  / max(running["n"], 1),
            "train_acc":  train_acc / 100.0,
            "train_lineage_acc": train_lin_acc / 100.0,
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_lineage_acc": val_metrics["lineage_acc"],
            "val_flat_acc": val_metrics["flat_acc"],
            "val_minority_floor": val_metrics["minority_floor"],
            "val_f1_per_class": val_metrics["f1_per_class"],
            "score": score,
        })
        print(
            f"epoch {epoch}/{epochs} done in {time.time()-t0:.1f}s | "
            f"train: loss={train_loss:.4f} acc={train_acc:.1f}% lin_acc={train_lin_acc:.1f}% | "
            f"val: loss={val_metrics['loss']:.4f} acc={100*val_metrics['flat_acc']:.1f}% "
            f"macro_f1={val_metrics['macro_f1']:.4f} lin_acc={100*val_metrics['lineage_acc']:.1f}% "
            f"min_class_f1={val_metrics['minority_floor']:.4f} | "
            f"score={score:.4f}{'  ★ best' if score > best_score else ''}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in unwrap_state_dict(model).items()}
            if ema:
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            if checkpoint_dir:
                ckpt = {
                    "model_state": best_state,
                    "ema_state": best_ema_state,
                    "epoch": epoch,
                    "score": best_score,
                    "val_metrics": val_metrics,
                }
                torch.save(ckpt, checkpoint_dir / "best_checkpoint.pt")
        else:
            no_improve += 1
            print(f"  no improvement for {no_improve}/{patience} epochs "
                  f"(best={best_score:.4f})", flush=True)

        if checkpoint_dir:
            # last_checkpoint.pt: overwritten every epoch — used for `--resume`.
            torch.save(
                {
                    "model_state": unwrap_state_dict(model),
                    "ema_state": ema.module.state_dict() if ema is not None else None,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "no_improve": no_improve,
                    "history": history,
                },
                checkpoint_dir / "last_checkpoint.pt",
            )
            with (checkpoint_dir / "history.json").open("w", encoding="utf-8") as fp:
                json.dump(history, fp, indent=2)

        if patience > 0 and no_improve >= patience and epoch >= min_epoch_floor:
            print(f"Early stopping at epoch {epoch}: no improvement for "
                  f"{no_improve} epochs (patience={patience}).", flush=True)
            break

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
