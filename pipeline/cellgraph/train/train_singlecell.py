"""M2 trainer — single-cell loop for the SingleCellModel baseline.

Goal of M2: validate that mask-conditioned Virchow2 + ROI pool + morph
features clears the M2 gate (hier_acc ≥ 0.65, no minority subtype with
F1 < 0.05). Once it passes, M3-M4 add the graph layer.

This trainer intentionally has NO graph batching / NO masked-cell SSL /
NO EMA — those come in M5. Keeping it simple makes M2 debuggable.

Parameter groups:
    - patch_embed (always trained, even if backbone otherwise frozen):
      lr × 2  — the new mask channels need fast learning.
    - LoRA params: lr × 1
    - heads + cell_head + lineage_head: lr × 2
    - Frozen base backbone: lr = 0 (no opt entry)

Loss:
    L = focal_subtype + 0.3 * ce_lineage_aux

Best checkpoint selection: macro_f1 on val, with a minority-floor penalty
matching the e2e/v6 recipe (helps avoid Mac2/B_Cells/Mac1 collapse).
"""
from __future__ import annotations

import contextlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


# ------------------------------------------------------------
# Mixed precision helpers
# ------------------------------------------------------------

def resolve_amp_dtype(precision: str):
    """Map 'fp32'/'bf16'/'fp16' to torch dtype (or None for fp32)."""
    if precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unknown precision {precision!r}; use fp32 / bf16 / fp16.")


@contextlib.contextmanager
def amp_context(amp_dtype):
    """Yield torch.amp.autocast if amp_dtype is set, else a no-op."""
    if amp_dtype is None:
        yield
    else:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            yield


def unwrap_state_dict(m: nn.Module):
    """Return state_dict for the underlying (uncompiled) module.

    `torch.compile` wraps the model in OptimizedModule whose state_dict adds
    a `_orig_mod.` prefix. We strip that so checkpoints stay compatible
    with both compiled and uncompiled models.
    """
    if hasattr(m, "_orig_mod"):
        return m._orig_mod.state_dict()
    return m.state_dict()


def load_into_uncompiled(m: nn.Module, sd: dict):
    """Load a state_dict into a model that may or may not be compiled."""
    target = m._orig_mod if hasattr(m, "_orig_mod") else m
    target.load_state_dict(sd)

from pipeline.cellgraph.train.losses import (
    ClassBalancedFocalLoss,
    LineageAuxLoss,
    WeightedFocalLoss,
    flat_target_from_hierarchy,
)


def _move_to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _count_flat_classes(loader, flat_offsets):
    counts = Counter()
    for batch in loader:
        flat = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
        counts.update(flat.tolist())
    total = sum(counts.values())
    return [counts[i] for i in range(len(flat_offsets) + counts and max(counts.keys()) + 1 or 0)] if False else \
           [counts.get(i, 0) for i in range(13)]


def class_counts_from_loader(loader, total_classes: int, flat_offsets):
    counts = Counter()
    for batch in loader:
        flat = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
        counts.update(flat.tolist())
    return [counts.get(i, 0) for i in range(total_classes)]


# ------------------------------------------------------------
# Build optimiser with grouped LRs
# ------------------------------------------------------------

def build_optimizer(model: nn.Module, lr_base: float = 2e-4, weight_decay: float = 1e-4):
    """LR schedule:
        backbone (frozen base attn weights)              : 0 (excluded entirely)
        patch_embed (new N-channel conv + bias)          : lr × 2
        LoRA params (lora_A, lora_B)                     : lr × 1
        cell_head + subtype_head + lineage_head + pool   : lr × 2
        anything else with requires_grad=True            : lr × 1
    """
    patch_embed_params, lora_params, head_params, other_params = [], [], [], []
    head_modules = ("cell_head", "subtype_head", "lineage_head", "pool")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "patch_embed.proj" in name:
            patch_embed_params.append(p)
        elif "lora_A" in name or "lora_B" in name:
            lora_params.append(p)
        elif any(name.startswith(h) for h in head_modules):
            head_params.append(p)
        else:
            other_params.append(p)

    groups = []
    if patch_embed_params:
        groups.append({"params": patch_embed_params, "lr": lr_base * 2.0})
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_base})
    if head_params:
        groups.append({"params": head_params, "lr": lr_base * 2.0})
    if other_params:
        groups.append({"params": other_params, "lr": lr_base})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


# ------------------------------------------------------------
# Eval pass
# ------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, flat_offsets, device, total_classes: int = 13,
             amp_dtype=None):
    model.eval()
    all_targets, all_preds = [], []
    all_lin_t, all_lin_p = [], []
    loss_total, n_total = 0.0, 0
    ce = nn.CrossEntropyLoss()
    for batch in loader:
        batch = _move_to_device(batch, device)
        with amp_context(amp_dtype):
            out = model(batch)
            flat_target = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
            loss = ce(out["subtype_logits"], flat_target)
        loss_total += float(loss) * batch["lineage"].size(0)
        n_total += batch["lineage"].size(0)
        all_preds.extend(out["subtype_logits"].argmax(dim=-1).cpu().tolist())
        all_targets.extend(flat_target.cpu().tolist())
        all_lin_p.extend(out["lineage_logits"].argmax(dim=-1).cpu().tolist())
        all_lin_t.extend(batch["lineage"].cpu().tolist())

    arr_t = np.asarray(all_targets); arr_p = np.asarray(all_preds)
    arr_lt = np.asarray(all_lin_t); arr_lp = np.asarray(all_lin_p)
    flat_acc = float((arr_t == arr_p).mean()) if len(arr_t) else 0.0
    lineage_acc = float((arr_lt == arr_lp).mean()) if len(arr_lt) else 0.0
    macro_f1 = float(f1_score(arr_t, arr_p, average="macro", labels=list(range(total_classes)),
                              zero_division=0))
    f1_per_class = f1_score(arr_t, arr_p, average=None, labels=list(range(total_classes)),
                            zero_division=0).tolist()
    minority_floor = float(min(f1_per_class)) if f1_per_class else 0.0
    return {
        "loss": loss_total / max(n_total, 1),
        "flat_acc": flat_acc,
        "lineage_acc": lineage_acc,
        "macro_f1": macro_f1,
        "minority_floor": minority_floor,
        "f1_per_class": f1_per_class,
    }


# ------------------------------------------------------------
# Train loop
# ------------------------------------------------------------

def train_singlecell(
    model: nn.Module,
    loaders: dict,
    *,
    flat_offsets,
    device,
    epochs: int = 25,
    lr_base: float = 2e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 1,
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
    checkpoint_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    log_every: int = 25,
):
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = loaders["train"], loaders["val"]

    if target_class_weight is None:
        # No explicit weights → fall back to class-balanced focal (Cui 2019).
        # Mild but works as an unconditional default.
        print("Counting class frequencies for class-balanced loss ...", flush=True)
        flat_counts = class_counts_from_loader(train_loader, total_classes=13, flat_offsets=flat_offsets)
        print(f"  flat-13 counts: {flat_counts}", flush=True)
        subtype_loss = ClassBalancedFocalLoss(
            class_counts=flat_counts, beta=0.999, gamma=focal_gamma,
            label_smoothing=label_smoothing,
        ).to(device)
        use_explicit_weights = False
    else:
        # Explicit per-class weights (Phikon recipe). The trainer drives the
        # alpha ramp via `subtype_loss.set_alpha(...)` per epoch.
        print(f"Using explicit class weights (max={float(target_class_weight.max()):.2f}, "
              f"min={float(target_class_weight.min()):.2f}); "
              f"deferred reweight start={deferred_reweight_start}, "
              f"ramp={deferred_reweight_ramp_epochs} epochs", flush=True)
        subtype_loss = WeightedFocalLoss(
            target_class_weight=target_class_weight,
            gamma=focal_gamma, label_smoothing=label_smoothing,
        ).to(device)
        subtype_loss.set_alpha(0.0)        # start uniform; will ramp up per epoch
        use_explicit_weights = True
    lineage_loss = LineageAuxLoss(weight=lineage_aux_weight).to(device)

    optimizer = build_optimizer(model, lr_base=lr_base, weight_decay=weight_decay)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable / 1e6:.2f} M", flush=True)

    # Mixed-precision setup. fp16 needs a GradScaler; bf16/fp32 don't.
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

    best_score = -float("inf")
    best_state = None
    history = []
    start_epoch = 1
    no_improve = 0
    min_epoch_floor = max(int(min_epochs), int(warmup_epochs) + 3)

    # Resume support: load last_checkpoint.pt to continue training where it stopped.
    # Loads BEFORE compile so the state_dict key names match the raw model.
    if resume_path is not None and Path(resume_path).exists():
        print(f"Resuming from {resume_path} ...", flush=True)
        ckpt = torch.load(resume_path, map_location=device)
        load_into_uncompiled(model, ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        history = ckpt.get("history", [])
        best_score = ckpt.get("best_score", best_score)
        no_improve = int(ckpt.get("no_improve", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"  resumed at epoch {start_epoch} (best_score={best_score:.4f}, "
              f"no_improve={no_improve})", flush=True)

    # Compile after weights are loaded. First forward pass takes ~30-60s to compile.
    if use_compile and hasattr(torch, "compile"):
        print(f"Compiling model with mode={compile_mode!r} (first step will be slow) ...",
              flush=True)
        model = torch.compile(model, mode=compile_mode)

    global_step = max(0, (start_epoch - 1) * len(train_loader))
    for epoch in range(start_epoch, epochs + 1):
        # Deferred reweight ramp: alpha = 0 before deferred_reweight_start; then
        # ramp linearly to 1.0 over deferred_reweight_ramp_epochs.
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
        running_loss, running_n = 0.0, 0
        running_correct = 0          # flat-13 subtype correct count
        running_lin_correct = 0      # lineage-aux correct count
        for step, batch in enumerate(train_loader, start=1):
            batch = _move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(amp_dtype):
                out = model(batch)
                flat_target = flat_target_from_hierarchy(batch["lineage"], batch["subtype"], flat_offsets)
                loss_main = subtype_loss(out["subtype_logits"], flat_target)
                loss_lin = lineage_loss(out["lineage_logits"], batch["lineage"])
                loss = loss_main + loss_lin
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
            global_step += 1

            with torch.no_grad():
                pred_flat = out["subtype_logits"].argmax(dim=-1)
                pred_lin = out["lineage_logits"].argmax(dim=-1)
                running_correct += int((pred_flat == flat_target).sum())
                running_lin_correct += int((pred_lin == batch["lineage"]).sum())
            running_loss += float(loss) * batch["lineage"].size(0)
            running_n += batch["lineage"].size(0)

            if step % log_every == 0 or step == len(train_loader):
                lr_now = optimizer.param_groups[0]["lr"]
                acc = 100.0 * running_correct / max(running_n, 1)
                lin_acc = 100.0 * running_lin_correct / max(running_n, 1)
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"| loss={loss.item():.4f} (main={float(loss_main):.4f} lin={float(loss_lin):.4f}) "
                    f"| acc={acc:.1f}% lin_acc={lin_acc:.1f}% "
                    f"| lr={lr_now:.2e} "
                    f"| {(running_n/(time.time()-t0)):.1f} samples/s",
                    flush=True,
                )

        train_loss = running_loss / max(running_n, 1)
        train_acc = 100.0 * running_correct / max(running_n, 1)
        train_lin_acc = 100.0 * running_lin_correct / max(running_n, 1)
        val_metrics = evaluate(model, val_loader, flat_offsets, device, amp_dtype=amp_dtype)
        score = val_metrics["macro_f1"] + minority_weight * val_metrics["minority_floor"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc / 100.0,
            "train_lineage_acc": train_lin_acc / 100.0,
            "val_loss": val_metrics["loss"],
            **{f"val_{k}": v for k, v in val_metrics.items() if k != "f1_per_class"},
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
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in unwrap_state_dict(model).items()
            }
            if checkpoint_dir:
                ckpt = {
                    "model_state": best_state,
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
            # last_checkpoint.pt: overwritten every epoch — used for `--resume`
            # after server reboot. Stores optimizer + scheduler state too so
            # cosine LR schedule continues smoothly. Unwraps the compiled
            # module so state_dict keys are stable across compile / no-compile.
            torch.save(
                {
                    "model_state": unwrap_state_dict(model),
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

        # Early stopping (after a min_epoch_floor warmup so we don't bail before LR has ramped).
        if patience > 0 and no_improve >= patience and epoch >= min_epoch_floor:
            print(f"Early stopping at epoch {epoch}: no improvement for "
                  f"{no_improve} epochs (patience={patience}).", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
