import contextlib
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn


# ------------------------------------------------------------
# Mixed-precision helpers (drop-in; ckpt format unchanged)
# ------------------------------------------------------------

def _resolve_amp_dtype(precision: str):
    if precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unknown precision {precision!r} (use fp32 / bf16 / fp16).")


@contextlib.contextmanager
def _amp_ctx(amp_dtype):
    if amp_dtype is None:
        yield
    else:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            yield

from pipeline.lib import config
from pipeline.lib.losses import classification_loss
from pipeline.lib.scheduler import build_scheduler
from pipeline.lib.checkpoint import (
    save_last_checkpoint,
    resolve_checkpoint_path,
    build_fallback_checkpoint_candidates,
    load_checkpoint,
)
from .metrics import hierarchical_accuracy


# ------------------------------------------------------------
# EMA (Step 7)
# ------------------------------------------------------------

class ModelEMA:
    """Exponential moving average of model parameters.

    Maintained as a deep-copied model in eval() mode. Updated after each
    optimizer.step(). At eval time, --use-ema picks this state over raw weights.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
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

    def state_dict(self):
        return self.module.state_dict()


# ------------------------------------------------------------
# Hierarchical Loss
# ------------------------------------------------------------

def _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts,
                               subtype_weight=1.0, lineage_weights=None, subtype_class_weights=None,
                               label_smoothing=0.0, focal_gamma=0.0,
                               flat_aux_weight=0.0,
                               aux_immune_stromal_weight=0.0, aux_focal_gamma=2.0,
                               aux_tumour_stromal_weight=0.0, aux_tumour_stromal_focal_gamma=2.0,
                               spatial_late_weight=0.0,
                               subtype_ood_class=False):
    # Level 1: Classify lineage (optionally class-weighted to upweight Immune)
    if lineage_weights is not None:
        lw = torch.tensor(lineage_weights, dtype=torch.float32, device=outputs["lineage"].device)
        lineage_loss = classification_loss(
            outputs["lineage"],
            lineage_targets,
            weight=lw,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )
    else:
        lineage_loss = classification_loss(
            outputs["lineage"],
            lineage_targets,
            weight=None,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )
    subtype_loss = 0.0

    # Level 2 — subtype loss.
    # Default (subtype_ood_class=False): teacher-forced. Each head only sees in-lineage
    #   samples. Off-lineage samples are masked out completely (no supervision for that head).
    # Step 3 (subtype_ood_class=True): K+1 OOD scheme. Every head sees every sample.
    #   In-lineage samples carry their real subtype label; off-lineage samples are
    #   labelled with class index K (the last "not-this-lineage" slot). Soft routing
    #   at inference drops that column and renormalises.
    for lineage_idx, k in enumerate(subtype_counts):
        head_name = f"lineage_{lineage_idx}"
        head_logits = outputs["subtype_logits"][head_name]

        if subtype_ood_class:
            target = torch.full_like(lineage_targets, fill_value=k)
            in_lineage = lineage_targets == lineage_idx
            target = torch.where(in_lineage, subtype_targets, target)
            sw = None
            # Per-subtype weights apply only to in-lineage classes; OOD class weight = 1.0.
            if subtype_class_weights is not None and lineage_idx in subtype_class_weights:
                sw = torch.tensor(
                    list(subtype_class_weights[lineage_idx]) + [1.0],
                    dtype=torch.float32,
                    device=head_logits.device,
                )
            subtype_loss = subtype_loss + classification_loss(
                head_logits, target, weight=sw,
                label_smoothing=label_smoothing, focal_gamma=focal_gamma,
            )
        else:
            mask = lineage_targets == lineage_idx
            if mask.sum() == 0:
                continue
            logits = head_logits[mask]
            target = subtype_targets[mask]
            sw = None
            if subtype_class_weights is not None and lineage_idx in subtype_class_weights:
                sw = torch.tensor(
                    subtype_class_weights[lineage_idx],
                    dtype=torch.float32,
                    device=logits.device,
                )
            subtype_loss = subtype_loss + classification_loss(
                logits, target, weight=sw,
                label_smoothing=label_smoothing, focal_gamma=focal_gamma,
            )

    total_loss = lineage_loss + subtype_weight * subtype_loss

    if flat_aux_weight > 0.0 and "flat_logits" in outputs:
        offsets = torch.tensor(
            [0] + list(np.cumsum(subtype_counts)[:-1]),
            dtype=torch.long,
            device=subtype_targets.device,
        )
        flat_targets = offsets[lineage_targets] + subtype_targets
        total_loss = total_loss + flat_aux_weight * classification_loss(
            outputs["flat_logits"],
            flat_targets,
            weight=None,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

    # Auxiliary Immune-vs-Stromal binary head: trained with focal loss only on
    # samples where GT lineage ∈ {Immune, Stromal}. Tumour samples are ignored
    # (they are not the source of the misclassification problem we're fixing).
    # Target: 0 = Immune, 1 = Stromal.
    if aux_immune_stromal_weight > 0.0 and "aux_immune_stromal" in outputs:
        immune_idx = config.LINEAGE_TO_INDEX["Immune"]
        stromal_idx = config.LINEAGE_TO_INDEX["Stromal"]
        is_imm = lineage_targets == immune_idx
        is_str = lineage_targets == stromal_idx
        mask = is_imm | is_str
        if mask.sum() > 0:
            aux_logits = outputs["aux_immune_stromal"][mask]
            aux_target = is_str[mask].long()  # 0=Immune, 1=Stromal
            aux_loss = classification_loss(
                aux_logits,
                aux_target,
                weight=None,
                label_smoothing=0.0,
                focal_gamma=aux_focal_gamma,
            )
            total_loss = total_loss + aux_immune_stromal_weight * aux_loss

    # Plan H: Auxiliary Tumour-vs-Stromal binary head — addresses Myoepi → Tumour
    # misrouting. Trained on samples where GT lineage ∈ {Tumour, Stromal}; Immune ignored.
    # Target: 0 = Tumour, 1 = Stromal.
    if aux_tumour_stromal_weight > 0.0 and "aux_tumour_stromal" in outputs:
        tumour_idx = config.LINEAGE_TO_INDEX["Tumour"]
        stromal_idx = config.LINEAGE_TO_INDEX["Stromal"]
        is_tum = lineage_targets == tumour_idx
        is_str = lineage_targets == stromal_idx
        mask_ts = is_tum | is_str
        if mask_ts.sum() > 0:
            aux_logits = outputs["aux_tumour_stromal"][mask_ts]
            aux_target = is_str[mask_ts].long()  # 0=Tumour, 1=Stromal
            aux_loss = classification_loss(
                aux_logits,
                aux_target,
                weight=None,
                label_smoothing=0.0,
                focal_gamma=aux_tumour_stromal_focal_gamma,
            )
            total_loss = total_loss + aux_tumour_stromal_weight * aux_loss

    # Step 5: spatial-only late-fusion head — full 13-class CE on the spatial_emb only.
    # This forces the spatial features to carry independent classification signal so they
    # can't be ignored by the downstream classifier when concatenated with deep features.
    if spatial_late_weight > 0.0 and "spatial_late_logits" in outputs:
        offsets = torch.tensor(
            [0] + list(np.cumsum(subtype_counts)[:-1]),
            dtype=torch.long,
            device=subtype_targets.device,
        )
        flat_targets = offsets[lineage_targets] + subtype_targets
        total_loss = total_loss + spatial_late_weight * classification_loss(
            outputs["spatial_late_logits"], flat_targets,
            weight=None, label_smoothing=label_smoothing, focal_gamma=focal_gamma,
        )

    return total_loss


# ------------------------------------------------------------
# Train Epoch
# ------------------------------------------------------------

def train_epoch(model, loader, optimizer, scheduler, device, subtype_counts,
                subtype_weight=1.0, lineage_weights=None, subtype_class_weights=None,
                label_smoothing=0.0, focal_gamma=0.0, grad_clip_norm=0.0,
                flat_aux_weight=0.0,
                aux_immune_stromal_weight=0.0, aux_focal_gamma=2.0,
                aux_tumour_stromal_weight=0.0, aux_tumour_stromal_focal_gamma=2.0,
                spatial_late_weight=0.0, subtype_ood_class=False,
                ema=None, amp_dtype=None, scaler=None):
    print("Starting train_epoch...", flush=True)
    model.train()
    running_loss = 0.0
    lineage_correct = 0
    subtype_correct = 0
    total = 0
    start_time = time.time()

    for step, batch in enumerate(loader, start=1):
        # Dataset returns (image, spatial, lineage, subtype) — 4-tuple format.
        images, spatial, lineage_targets, subtype_targets = batch
        images = images.to(device)
        spatial = spatial.to(device)
        lineage_targets = lineage_targets.to(device)
        subtype_targets = subtype_targets.to(device)

        optimizer.zero_grad()
        with _amp_ctx(amp_dtype):
            outputs = model(images, spatial=spatial)
            loss = _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts,
                                              subtype_weight, lineage_weights, subtype_class_weights,
                                              label_smoothing=label_smoothing, focal_gamma=focal_gamma,
                                              flat_aux_weight=flat_aux_weight,
                                              aux_immune_stromal_weight=aux_immune_stromal_weight,
                                              aux_focal_gamma=aux_focal_gamma,
                                              aux_tumour_stromal_weight=aux_tumour_stromal_weight,
                                              aux_tumour_stromal_focal_gamma=aux_tumour_stromal_focal_gamma,
                                              spatial_late_weight=spatial_late_weight,
                                              subtype_ood_class=subtype_ood_class)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)

        running_loss += loss.item() * images.size(0)

        lineage_preds = outputs["lineage"].argmax(dim=1)
        lineage_correct += (lineage_preds == lineage_targets).sum().item()

        lineage_pred_np = lineage_preds.cpu().numpy()
        subtype_pred_list = []
        for i in range(images.size(0)):
            head = f"lineage_{lineage_pred_np[i]}"
            head_logits = outputs["subtype_logits"][head][i]
            # Step 3: when K+1 OOD class is enabled, argmax only over the first K columns.
            k = subtype_counts[lineage_pred_np[i]]
            if subtype_ood_class:
                head_logits = head_logits[:k]
            subtype_pred_list.append(int(head_logits.argmax()))
        subtype_preds = torch.tensor(subtype_pred_list, device=device)
        subtype_correct += (subtype_preds == subtype_targets).sum().item()

        total += images.size(0)

        if step % 10 == 0 or step == len(loader):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time
            lin_acc = lineage_correct / total
            sub_acc = subtype_correct / total
            print(f"  train batch {step}/{len(loader)} | loss={loss.item():.4f} | lineage_acc={lin_acc:.4f} | subtype_acc={sub_acc:.4f} | lr={lr:.2e} | elapsed={elapsed:.1f}s", flush=True)

    total_time = time.time() - start_time
    print(f"Finished train_epoch in {total_time:.1f}s", flush=True)
    return running_loss / len(loader.dataset)


# ------------------------------------------------------------
# Aux Fusion (eval-time)
# ------------------------------------------------------------

def _fuse_lineage_with_aux(lineage_logits,
                           aux_imm_str_logits, fusion_threshold: float,
                           aux_tum_str_logits=None, aux_tum_str_threshold: float = 0.0):
    """Two-stage fusion of the main lineage head with up to two binary aux heads.

    Stage 1 (Immune-vs-Stromal): when the main head's argmax is Immune or Stromal AND
        |P(Immune) - P(Stromal)| < fusion_threshold, defer to aux_imm_str.
    Stage 2 (Tumour-vs-Stromal, Plan H): when the main head's argmax is Tumour or Stromal AND
        |P(Tumour) - P(Stromal)| < aux_tum_str_threshold, defer to aux_tum_str.

    Either threshold can be 0 (or aux logits None) to disable that stage. Both stages
    are independent — a sample on the Imm-Str border won't be touched by Stage 2 and
    vice versa.

    Returns: tensor of predicted lineage indices.
    """
    main_preds = lineage_logits.argmax(dim=1)
    main_probs = torch.softmax(lineage_logits, dim=1)
    immune_idx = config.LINEAGE_TO_INDEX["Immune"]
    stromal_idx = config.LINEAGE_TO_INDEX["Stromal"]
    tumour_idx = config.LINEAGE_TO_INDEX["Tumour"]

    # Stage 1 — Immune-vs-Stromal aux fusion (existing behaviour, unchanged).
    if fusion_threshold > 0.0 and aux_imm_str_logits is not None:
        p_imm = main_probs[:, immune_idx]
        p_str = main_probs[:, stromal_idx]
        is_imm_or_str = (main_preds == immune_idx) | (main_preds == stromal_idx)
        uncertain = is_imm_or_str & ((p_imm - p_str).abs() < fusion_threshold)
        if uncertain.sum() > 0:
            aux_preds = aux_imm_str_logits.argmax(dim=1)  # 0=Immune, 1=Stromal
            aux_lineage = torch.where(
                aux_preds == 0,
                torch.full_like(main_preds, immune_idx),
                torch.full_like(main_preds, stromal_idx),
            )
            main_preds = torch.where(uncertain, aux_lineage, main_preds)

    # Stage 2 — Plan H Tumour-vs-Stromal aux fusion.
    if aux_tum_str_threshold > 0.0 and aux_tum_str_logits is not None:
        p_tum = main_probs[:, tumour_idx]
        p_str = main_probs[:, stromal_idx]
        is_tum_or_str = (main_preds == tumour_idx) | (main_preds == stromal_idx)
        uncertain = is_tum_or_str & ((p_tum - p_str).abs() < aux_tum_str_threshold)
        if uncertain.sum() > 0:
            aux_preds = aux_tum_str_logits.argmax(dim=1)  # 0=Tumour, 1=Stromal
            aux_lineage = torch.where(
                aux_preds == 0,
                torch.full_like(main_preds, tumour_idx),
                torch.full_like(main_preds, stromal_idx),
            )
            main_preds = torch.where(uncertain, aux_lineage, main_preds)

    return main_preds


# ------------------------------------------------------------
# Eval Epoch
# ------------------------------------------------------------

def eval_epoch(model, loader, device, subtype_counts, label_smoothing=0.0, focal_gamma=0.0,
               aux_fusion_threshold=0.0, aux_tumour_stromal_fusion_threshold=0.0,
               subtype_ood_class=False, amp_dtype=None):
    print("Starting eval_epoch...", flush=True)
    model.eval()
    running_loss = 0.0
    lineage_correct = 0
    subtype_correct = 0
    hier_correct = 0
    start_time = time.time()
    all_lineage_targets = []
    all_lineage_preds = []
    all_subtype_targets = []
    all_subtype_preds = []

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            images, spatial, lineage_targets, subtype_targets = batch
            images = images.to(device)
            spatial = spatial.to(device)
            lineage_targets = lineage_targets.to(device)
            subtype_targets = subtype_targets.to(device)

            with _amp_ctx(amp_dtype):
                outputs = model(images, spatial=spatial)
                loss = _compute_hierarchical_loss(
                    outputs,
                    lineage_targets,
                    subtype_targets,
                    subtype_counts,
                    label_smoothing=label_smoothing,
                    focal_gamma=focal_gamma,
                    subtype_ood_class=subtype_ood_class,
                )
            running_loss += loss.item() * images.size(0)

            batch_results = hierarchical_accuracy(
                outputs, lineage_targets, subtype_targets,
                subtype_counts=subtype_counts, subtype_ood_class=subtype_ood_class,
            )
            lineage_correct += batch_results["lineage_correct"]
            subtype_correct += batch_results["subtype_correct"]
            hier_correct += batch_results.get("hier_correct", 0)

            # Fused lineage prediction (uses aux Immune-vs-Stromal and Tumour-vs-Stromal
            # heads when main is uncertain on the respective boundary).
            lineage_preds = _fuse_lineage_with_aux(
                outputs["lineage"],
                outputs.get("aux_immune_stromal"),
                aux_fusion_threshold,
                aux_tum_str_logits=outputs.get("aux_tumour_stromal"),
                aux_tum_str_threshold=aux_tumour_stromal_fusion_threshold,
            )
            subtype_pred_list = []
            for i in range(images.size(0)):
                lin_idx = int(lineage_preds[i])
                head = f"lineage_{lin_idx}"
                head_logits = outputs["subtype_logits"][head][i]
                if subtype_ood_class:
                    head_logits = head_logits[: subtype_counts[lin_idx]]
                subtype_pred_list.append(int(head_logits.argmax()))
            subtype_preds = torch.tensor(subtype_pred_list, device=device)

            all_lineage_targets.extend(lineage_targets.cpu().tolist())
            all_lineage_preds.extend(lineage_preds.cpu().tolist())
            all_subtype_targets.extend(subtype_targets.cpu().tolist())
            all_subtype_preds.extend(subtype_preds.cpu().tolist())

            if step % 10 == 0 or step == len(loader):
                elapsed = time.time() - start_time
                batch_lineage_acc = batch_results["lineage_correct"] / images.size(0)
                batch_subtype_acc = batch_results["subtype_correct"] / images.size(0)
                print(f"  eval batch {step}/{len(loader)} | loss={loss.item():.4f} | lineage_acc={batch_lineage_acc:.4f} | subtype_acc={batch_subtype_acc:.4f} | elapsed={elapsed:.1f}s", flush=True)

    total = len(loader.dataset)
    total_time = time.time() - start_time
    print(f"Finished eval_epoch in {total_time:.1f}s", flush=True)
    lineage_macro_f1 = f1_score(all_lineage_targets, all_lineage_preds, average="macro", zero_division=0)
    subtype_macro_f1 = f1_score(all_subtype_targets, all_subtype_preds, average="macro", zero_division=0)

    # Per-class F1 for the two most collapse-prone minority subtypes.
    # Prolif_Invasive_Tumor: Tumour lineage (idx 0), local subtype idx 1
    # Macrophages_2:         Immune lineage (idx 1), local subtype idx 4
    import numpy as _np
    _lin = _np.array(all_lineage_targets)
    _stgt = _np.array(all_subtype_targets)
    _sprd = _np.array(all_subtype_preds)
    _prolif_local = config.SUBTYPE_LOCAL_INDEX["Tumour"]["Prolif_Invasive_Tumor"]
    _mac2_local   = config.SUBTYPE_LOCAL_INDEX["Immune"]["Macrophages_2"]
    _tmask = _lin == config.LINEAGE_TO_INDEX["Tumour"]
    _imask = _lin == config.LINEAGE_TO_INDEX["Immune"]
    prolif_f1 = float(f1_score(_stgt[_tmask] == _prolif_local, _sprd[_tmask] == _prolif_local, zero_division=0)) if _tmask.sum() > 0 else 0.0
    mac2_f1   = float(f1_score(_stgt[_imask] == _mac2_local,   _sprd[_imask] == _mac2_local,   zero_division=0)) if _imask.sum() > 0 else 0.0

    return {
        "loss": running_loss / total,
        "lineage_acc": lineage_correct / total,
        "subtype_acc": subtype_correct / total,
        "hier_acc": hier_correct / total,
        "lineage_macro_f1": lineage_macro_f1,
        "subtype_macro_f1": subtype_macro_f1,
        "prolif_f1": prolif_f1,
        "mac2_f1": mac2_f1,
    }


# ------------------------------------------------------------
# Train Loop
# ------------------------------------------------------------

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=10,
    lr=2e-4,
    weight_decay=1e-4,
    warmup_ratio=0.1,
    checkpoint_dir=None,
    resume_path=None,
    subtype_counts=None,
    patience=10,
    subtype_weight=1.0,
    lineage_weights=None,
    subtype_class_weights=None,
    label_smoothing=0.0,
    focal_gamma=0.0,
    grad_clip_norm=0.0,
    flat_aux_weight=0.0,
    deferred_reweight_start=1,
    deferred_reweight_ramp_epochs=0,
    best_criterion="weighted_f1",
    best_lineage_weight=0.5,
    best_subtype_weight=0.5,
    best_minority_weight=0.3,
    aux_immune_stromal_weight=0.0,
    aux_focal_gamma=2.0,
    aux_fusion_threshold=0.0,
    aux_tumour_stromal_weight=0.0,
    aux_tumour_stromal_focal_gamma=2.0,
    aux_tumour_stromal_fusion_threshold=0.0,
    spatial_late_weight=0.0,
    subtype_ood_class=False,
    use_ema=False,
    ema_decay=0.999,
    precision="fp32",
):
    checkpoint_dir = Path(checkpoint_dir or config.MODEL_ROOT)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Differential learning rates: backbone gets 0.1x, projection 0.5x, heads 1x, subtype heads 2x
    # This prevents the large pretrained backbone from dominating and lets classification heads learn faster.
    fast_head_modules = []
    for attr in ("flat_head", "aux_immune_stromal_head", "aux_tumour_stromal_head",
                 "spatial_late_head", "lineage_adapters"):
        if hasattr(model, attr) and getattr(model, attr) is not None:
            fast_head_modules.append(getattr(model, attr))
    spatial_modules = [model.spatial_encoder] if getattr(model, "spatial_encoder", None) is not None else []
    if hasattr(model, "backbone"):
        # ViT / ResNet / Foundation: backbone attribute. Filter on requires_grad so frozen
        # params don't bloat the optimizer's momentum buffers (relevant when LoRA is active).
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": lr * 0.1})
        param_groups.extend([
            {"params": model.projection.parameters(),   "lr": lr * 0.5},
            {"params": model.lineage_head.parameters(), "lr": lr},
            {"params": model.subtype_heads.parameters(),"lr": lr * 2.0},
        ])
        if spatial_modules:
            param_groups.append({"params": [p for m in spatial_modules for p in m.parameters()], "lr": lr})
        if fast_head_modules:
            param_groups.append({"params": [p for m in fast_head_modules for p in m.parameters()], "lr": lr * 2.0})
    elif hasattr(model, "features"):
        # MobileNet: features attribute
        param_groups = [
            {"params": model.features.parameters(),     "lr": lr * 0.1},
            {"params": model.projection.parameters(),   "lr": lr * 0.5},
            {"params": model.lineage_head.parameters(), "lr": lr},
            {"params": model.subtype_heads.parameters(),"lr": lr * 2.0},
        ]
        if spatial_modules:
            param_groups.append({"params": [p for m in spatial_modules for p in m.parameters()], "lr": lr})
        if fast_head_modules:
            param_groups.append({"params": [p for m in fast_head_modules for p in m.parameters()], "lr": lr * 2.0})
    else:
        param_groups = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    subtype_counts = subtype_counts or [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    scheduler = build_scheduler(optimizer, train_loader, epochs, warmup_ratio)

    history = []
    best_loss = float("inf")
    best_score = float("-inf")
    no_improve = 0
    start_epoch = 1

    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler)
        history = checkpoint.get("history", [])
        best_loss = checkpoint.get("best_loss", best_loss)
        best_score = checkpoint.get("best_score", best_score)
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch}")

    if start_epoch > epochs:
        print(
            f"Resume checkpoint already reached target epochs (start_epoch={start_epoch}, target_epochs={epochs}). "
            f"Skipping training and returning loaded model.",
            flush=True,
        )
        return model, history

    ema = ModelEMA(model, decay=ema_decay) if use_ema else None
    if ema is not None:
        print(f"EMA enabled (decay={ema_decay})", flush=True)

    amp_dtype = _resolve_amp_dtype(precision)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype is torch.float16 else None
    print(f"Precision: {precision} (autocast {'on' if amp_dtype is not None else 'off'}, "
          f"GradScaler {'on' if scaler is not None else 'off'})", flush=True)

    def _scheduled_weight(target, alpha):
        return 1.0 + alpha * (target - 1.0)

    def _scheduled_lineage_weights(epoch):
        if lineage_weights is None:
            return None
        if epoch < deferred_reweight_start:
            alpha = 0.0
        elif deferred_reweight_ramp_epochs <= 0:
            alpha = 1.0
        else:
            alpha = min(1.0, float(epoch - deferred_reweight_start + 1) / float(deferred_reweight_ramp_epochs))
        return [_scheduled_weight(w, alpha) for w in lineage_weights]

    def _scheduled_subtype_weights(epoch):
        if subtype_class_weights is None:
            return None
        if epoch < deferred_reweight_start:
            alpha = 0.0
        elif deferred_reweight_ramp_epochs <= 0:
            alpha = 1.0
        else:
            alpha = min(1.0, float(epoch - deferred_reweight_start + 1) / float(deferred_reweight_ramp_epochs))
        return {
            lin_idx: [_scheduled_weight(w, alpha) for w in weights]
            for lin_idx, weights in subtype_class_weights.items()
        }

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        active_lineage_weights = _scheduled_lineage_weights(epoch)
        active_subtype_weights = _scheduled_subtype_weights(epoch)
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, subtype_counts,
                                 subtype_weight=subtype_weight, lineage_weights=active_lineage_weights,
                                 subtype_class_weights=active_subtype_weights,
                                 label_smoothing=label_smoothing,
                                 focal_gamma=focal_gamma,
                                 grad_clip_norm=grad_clip_norm,
                                 flat_aux_weight=flat_aux_weight,
                                 aux_immune_stromal_weight=aux_immune_stromal_weight,
                                 aux_focal_gamma=aux_focal_gamma,
                                 aux_tumour_stromal_weight=aux_tumour_stromal_weight,
                                 aux_tumour_stromal_focal_gamma=aux_tumour_stromal_focal_gamma,
                                 spatial_late_weight=spatial_late_weight,
                                 subtype_ood_class=subtype_ood_class,
                                 ema=ema,
                                 amp_dtype=amp_dtype, scaler=scaler)
        val_metrics = eval_epoch(
            model,
            val_loader,
            device,
            subtype_counts,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
            aux_fusion_threshold=aux_fusion_threshold,
            aux_tumour_stromal_fusion_threshold=aux_tumour_stromal_fusion_threshold,
            subtype_ood_class=subtype_ood_class,
            amp_dtype=amp_dtype,
        )
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"lineage_acc={val_metrics['lineage_acc']:.4f} | "
            f"subtype_acc={val_metrics['subtype_acc']:.4f} | "
            f"lineage_f1={val_metrics['lineage_macro_f1']:.4f} | "
            f"subtype_f1={val_metrics['subtype_macro_f1']:.4f} | "
            f"hier_acc={val_metrics['hier_acc']:.4f} | "
            f"prolif_f1={val_metrics['prolif_f1']:.4f} | "
            f"mac2_f1={val_metrics['mac2_f1']:.4f} | "
            f"focal_gamma={focal_gamma:.2f} | "
            f"label_smoothing={label_smoothing:.3f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({"epoch": epoch, **val_metrics, "train_loss": train_loss})
        print(f"Saving checkpoint for epoch {epoch}...", flush=True)

        weighted_acc_score = (
            best_lineage_weight * val_metrics["lineage_acc"]
            + best_subtype_weight * val_metrics["subtype_acc"]
        )
        weighted_f1_score = (
            best_lineage_weight * val_metrics["lineage_macro_f1"]
            + best_subtype_weight * val_metrics["subtype_macro_f1"]
        )
        # minority_f1: adds a floor term on the two most collapse-prone classes.
        # Uses min(prolif_f1, mac2_f1) so that collapse of EITHER class tanks the score.
        minority_f1_score = (
            best_lineage_weight * val_metrics["lineage_macro_f1"]
            + best_subtype_weight * val_metrics["subtype_macro_f1"]
            + best_minority_weight * min(val_metrics["prolif_f1"], val_metrics["mac2_f1"])
        )
        if best_criterion == "minority_f1":
            current_score = minority_f1_score
        elif best_criterion == "weighted_f1":
            current_score = weighted_f1_score
        elif best_criterion == "hier_acc":
            # True hierarchical accuracy: BOTH lineage and subtype must be
            # correct. Most stringent / closest to deployment metric.
            current_score = val_metrics["hier_acc"]
        else:
            current_score = weighted_acc_score
        if best_criterion == "loss":
            improved = val_metrics["loss"] < best_loss
        else:
            improved = current_score > best_score

        saved_path = save_last_checkpoint(
            checkpoint_dir,
            model,
            optimizer,
            scheduler,
            epoch,
            history,
            best_loss,
            best_score,
            best_criterion,
        )
        print(f"Checkpoint saved: {saved_path}", flush=True)

        if improved:
            best_loss = val_metrics["loss"]
            best_score = current_score
            no_improve = 0
            best_path = checkpoint_dir / "best_checkpoint.pt"
            print(f"Saving best checkpoint to {best_path}", flush=True)
            ckpt_payload = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
                "best_loss": best_loss,
                "best_score": best_score,
                "best_criterion": best_criterion,
            }
            if ema is not None:
                ckpt_payload["ema_state"] = ema.state_dict()
            torch.save(ckpt_payload, best_path)
            print(f"Best checkpoint saved: {best_path}", flush=True)
        else:
            no_improve += 1
            print(
                f"  No improvement for {no_improve}/{patience} epochs "
                f"(best_loss={best_loss:.4f}, best_score={best_score:.4f}, criterion={best_criterion})",
                flush=True,
            )
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience} reached)", flush=True)
                break

    # Final analysis and suggestions
    current_lr = optimizer.param_groups[0]['lr']
    current_batch_size = train_loader.batch_size
    analyze_training_and_suggest_hyperparameters(history, train_loader, val_loader, current_lr, current_batch_size)

    return model, history


# ------------------------------------------------------------
# Diagnostics (informational; not invoked inside train loop)
# ------------------------------------------------------------

def adjust_hyperparameters_dynamically(optimizer, scheduler, history, epoch, min_lr=1e-6, max_lr=1e-2):
    """
    Dynamically adjust hyperparameters based on training progress.
    """
    if len(history) < 2:
        return  # Need at least 2 epochs to detect trends

    current_lr = optimizer.param_groups[0]['lr']
    recent_losses = [h['loss'] for h in history[-3:]]  # Last 3 validation losses
    recent_train_losses = [h['train_loss'] for h in history[-3:]]

    # Check for overfitting (train loss much lower than val loss)
    if len(recent_train_losses) >= 2 and len(recent_losses) >= 2:
        avg_train_loss = np.mean(recent_train_losses)
        avg_val_loss = np.mean(recent_losses)
        if avg_train_loss < avg_val_loss * 0.7:  # Overfitting detected
            print(f"  Overfitting detected (train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f})")
            # Reduce learning rate to prevent further overfitting
            new_lr = max(current_lr * 0.8, min_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"  Reduced learning rate to {new_lr:.2e}")

    # Check for slow convergence (loss not decreasing)
    if len(recent_losses) >= 3:
        if recent_losses[-1] > recent_losses[-2] > recent_losses[-3]:
            print(f"  Loss increasing - reducing learning rate")
            new_lr = max(current_lr * 0.5, min_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"  Reduced learning rate to {new_lr:.2e}")
        elif np.std(recent_losses) < 0.01 and recent_losses[-1] > 0.1:  # Stable but high loss
            print(f"  Training stable but loss high - increasing learning rate slightly")
            new_lr = min(current_lr * 1.2, max_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"  Increased learning rate to {new_lr:.2e}")

    # Check for very slow learning
    if len(history) >= 5:
        early_loss = history[0]['loss']
        current_loss = history[-1]['loss']
        improvement = (early_loss - current_loss) / early_loss
        if improvement < 0.1 and epoch > 5:  # Less than 10% improvement after 5 epochs
            print(f"  Slow convergence detected ({improvement:.1%} improvement) - boosting learning rate")
            new_lr = min(current_lr * 1.5, max_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"  Increased learning rate to {new_lr:.2e}")


def analyze_training_and_suggest_hyperparameters(history, train_loader, val_loader, current_lr, current_batch_size):
    """
    Analyze training history and provide hyperparameter tuning suggestions.
    """
    if len(history) < 5:
        print("Not enough training history for analysis. Need at least 5 epochs.")
        return

    # Extract metrics
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['loss'] for h in history]
    val_lineage_accs = [h['lineage_acc'] for h in history]
    val_subtype_accs = [h['subtype_acc'] for h in history]

    # Calculate trends
    recent_train_loss = np.mean(train_losses[-3:])
    recent_val_loss = np.mean(val_losses[-3:])
    initial_train_loss = np.mean(train_losses[:3])
    initial_val_loss = np.mean(val_losses[:3])

    final_lineage_acc = val_lineage_accs[-1]
    final_subtype_acc = val_subtype_accs[-1]

    # Overfitting indicators
    overfitting = recent_train_loss < recent_val_loss * 0.8  # Train loss much lower than val loss

    # Convergence indicators
    loss_decreasing = val_losses[-1] < val_losses[0] * 0.9
    slow_convergence = np.std(val_losses[-5:]) < 0.01  # Very stable but not improving

    # Accuracy indicators
    good_lineage_acc = final_lineage_acc > 0.85
    good_subtype_acc = final_subtype_acc > 0.75

    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING ANALYSIS & SUGGESTIONS")
    print("="*60)

    suggestions = []

    # Batch size analysis
    if len(train_loader) < 50:  # Few batches per epoch
        suggestions.append("Batch size too large - consider reducing batch_size (e.g., from {} to {}) for more gradient updates per epoch".format(
            current_batch_size, max(8, current_batch_size // 2)))
    elif len(train_loader) > 500:  # Too many batches
        suggestions.append("Batch size too small - consider increasing batch_size (e.g., from {} to {}) for faster training".format(
            current_batch_size, min(128, current_batch_size * 2)))

    # Learning rate analysis
    if not loss_decreasing and final_lineage_acc < 0.7:
        suggestions.append("Learning rate too low - try increasing lr (e.g., from {:.0e} to {:.0e})".format(
            current_lr, current_lr * 2))
    elif slow_convergence and final_lineage_acc > 0.8:
        suggestions.append("Learning rate too high - try decreasing lr (e.g., from {:.0e} to {:.0e}) for better convergence".format(
            current_lr, current_lr * 0.5))

    # Overfitting analysis
    if overfitting:
        suggestions.append("Overfitting detected - try increasing dropout, adding data augmentation, or using weight decay")
        suggestions.append("Consider early stopping or reducing model complexity")

    # Underfitting analysis
    if final_lineage_acc < 0.6 and final_subtype_acc < 0.5:
        suggestions.append("Underfitting detected - try increasing model capacity or training longer")
        suggestions.append("Consider using a different backbone (e.g., switch from mobilenet to resnet)")

    # Subtype performance
    if final_lineage_acc > 0.8 and final_subtype_acc < 0.6:
        suggestions.append("Good lineage accuracy but poor subtype - focus on subtype head training")
        suggestions.append("Try increasing subtype_weight in loss function or using separate learning rates")

    # Training stability
    loss_variance = np.var(val_losses)
    if loss_variance > 0.1:
        suggestions.append("Unstable training - try reducing learning rate or using gradient clipping")
    elif loss_variance < 0.001 and not good_subtype_acc:
        suggestions.append("Training too stable but not converging - try increasing learning rate or adding noise")

    # Epoch analysis
    if len(history) >= 10 and val_losses[-1] > val_losses[-5]:
        suggestions.append("Validation loss increasing - consider early stopping or learning rate scheduling")

    # Performance-based suggestions
    if good_lineage_acc and good_subtype_acc:
        print("✓ Excellent performance achieved!")
        suggestions.append("Model performing well - consider fine-tuning with smaller learning rate")
    elif good_lineage_acc:
        print("✓ Good lineage performance, focus on subtype improvement")
    else:
        print("⚠ Performance needs improvement")

    print(f"\nFinal Metrics: Lineage Acc={final_lineage_acc:.4f}, Subtype Acc={final_subtype_acc:.4f}")
    print(f"Training Trend: Loss decreased {((initial_val_loss - recent_val_loss) / initial_val_loss * 100):+.1f}%")

    if suggestions:
        print("\nSuggested Improvements:")
        for i, suggestion in enumerate(suggestions, 1):
            print(f"{i}. {suggestion}")
    else:
        print("\nNo major issues detected. Training parameters seem reasonable.")

    print("="*60)
