import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn

import config
from train.metrics import hierarchical_accuracy


def _classification_loss(logits, targets, weight=None, label_smoothing=0.0, focal_gamma=0.0):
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


def _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts,
                               subtype_weight=1.0, lineage_weights=None, subtype_class_weights=None,
                               label_smoothing=0.0, focal_gamma=0.0,
                               aux_immune_stromal_weight=0.0, aux_focal_gamma=2.0,
                               aux_tumour_stromal_weight=0.0, aux_tumour_stromal_focal_gamma=2.0):
    # Level 1: Classify lineage (optionally class-weighted to upweight Immune)
    if lineage_weights is not None:
        lw = torch.tensor(lineage_weights, dtype=torch.float32, device=outputs["lineage"].device)
        lineage_loss = _classification_loss(
            outputs["lineage"],
            lineage_targets,
            weight=lw,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )
    else:
        lineage_loss = _classification_loss(
            outputs["lineage"],
            lineage_targets,
            weight=None,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )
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

        # Per-subtype class weights for this lineage head
        sw = None
        if subtype_class_weights is not None and lineage_idx in subtype_class_weights:
            sw = torch.tensor(
                subtype_class_weights[lineage_idx],
                dtype=torch.float32,
                device=logits.device,
            )
        subtype_loss = subtype_loss + _classification_loss(
            logits,
            target,
            weight=sw,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

    total_loss = lineage_loss + subtype_weight * subtype_loss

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
            aux_loss = _classification_loss(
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
            aux_loss = _classification_loss(
                aux_logits,
                aux_target,
                weight=None,
                label_smoothing=0.0,
                focal_gamma=aux_tumour_stromal_focal_gamma,
            )
            total_loss = total_loss + aux_tumour_stromal_weight * aux_loss

    return total_loss


def _build_scheduler(optimizer, train_loader, epochs, warmup_ratio):
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_last_checkpoint(checkpoint_dir: Path, model, optimizer, scheduler, epoch, history, best_loss, best_score, best_criterion):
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


def _build_fallback_checkpoint_candidates(checkpoint_path: Path):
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
        # Prioritize epoch checkpoints by descending epoch number.
        epoch_ckpts = sorted(parent.glob("checkpoint_epoch*.pt"), reverse=True)
        for p in epoch_ckpts:
            _add(p)

        # Common aliases used by this training loop.
        _add(parent / "best_checkpoint.pt")
        _add(parent / "last_checkpoint.pt")

        # Finally, try any remaining .pt files.
        for p in sorted(parent.glob("*.pt"), reverse=True):
            _add(p)

    return [p for p in candidates if p.exists()]


def _load_checkpoint(checkpoint_path: Path, model, optimizer, scheduler):
    resolved_path = _resolve_checkpoint_path(checkpoint_path)
    candidates = _build_fallback_checkpoint_candidates(resolved_path)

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
            # Corrupt/incomplete checkpoint or unexpected schema; try older candidate.
            print(f"Skipping invalid checkpoint {candidate}: {exc}", flush=True)
            last_error = exc

    raise RuntimeError(
        f"Failed to load any valid checkpoint near {checkpoint_path}. "
        f"Tried: {[str(p) for p in candidates]}"
    ) from last_error


def train_epoch(model, loader, optimizer, scheduler, device, subtype_counts,
                subtype_weight=1.0, lineage_weights=None, subtype_class_weights=None,
                label_smoothing=0.0, focal_gamma=0.0, grad_clip_norm=0.0,
                aux_immune_stromal_weight=0.0, aux_focal_gamma=2.0,
                aux_tumour_stromal_weight=0.0, aux_tumour_stromal_focal_gamma=2.0):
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
        outputs = model(images, spatial=spatial)
        loss = _compute_hierarchical_loss(outputs, lineage_targets, subtype_targets, subtype_counts,
                                          subtype_weight, lineage_weights, subtype_class_weights,
                                          label_smoothing=label_smoothing, focal_gamma=focal_gamma,
                                          aux_immune_stromal_weight=aux_immune_stromal_weight,
                                          aux_focal_gamma=aux_focal_gamma,
                                          aux_tumour_stromal_weight=aux_tumour_stromal_weight,
                                          aux_tumour_stromal_focal_gamma=aux_tumour_stromal_focal_gamma)
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)

        lineage_preds = outputs["lineage"].argmax(dim=1)
        lineage_correct += (lineage_preds == lineage_targets).sum().item()

        lineage_pred_np = lineage_preds.cpu().numpy()
        subtype_pred_list = []
        for i in range(images.size(0)):
            head = f"lineage_{lineage_pred_np[i]}"
            subtype_pred_list.append(int(outputs["subtype_logits"][head][i].argmax()))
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


def eval_epoch(model, loader, device, subtype_counts, label_smoothing=0.0, focal_gamma=0.0,
               aux_fusion_threshold=0.0, aux_tumour_stromal_fusion_threshold=0.0):
    print("Starting eval_epoch...", flush=True)
    model.eval()
    running_loss = 0.0
    lineage_correct = 0
    subtype_correct = 0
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

            outputs = model(images, spatial=spatial)
            loss = _compute_hierarchical_loss(
                outputs,
                lineage_targets,
                subtype_targets,
                subtype_counts,
                label_smoothing=label_smoothing,
                focal_gamma=focal_gamma,
            )
            running_loss += loss.item() * images.size(0)

            batch_results = hierarchical_accuracy(outputs, lineage_targets, subtype_targets)
            lineage_correct += batch_results["lineage_correct"]
            subtype_correct += batch_results["subtype_correct"]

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
                head = f"lineage_{int(lineage_preds[i])}"
                subtype_pred_list.append(int(outputs["subtype_logits"][head][i].argmax()))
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
        "lineage_macro_f1": lineage_macro_f1,
        "subtype_macro_f1": subtype_macro_f1,
        "prolif_f1": prolif_f1,
        "mac2_f1": mac2_f1,
    }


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
):
    checkpoint_dir = Path(checkpoint_dir or config.MODEL_ROOT)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Differential learning rates: backbone gets 0.1x, projection 0.5x, heads 1x, subtype heads 2x
    # This prevents the large pretrained backbone from dominating and lets classification heads learn faster.
    if hasattr(model, "backbone"):
        # ViT / ResNet: backbone attribute
        param_groups = [
            {"params": model.backbone.parameters(),     "lr": lr * 0.1},
            {"params": model.projection.parameters(),   "lr": lr * 0.5},
            {"params": model.lineage_head.parameters(), "lr": lr},
            {"params": model.subtype_heads.parameters(),"lr": lr * 2.0},
        ]
    elif hasattr(model, "features"):
        # MobileNet: features attribute
        param_groups = [
            {"params": model.features.parameters(),     "lr": lr * 0.1},
            {"params": model.projection.parameters(),   "lr": lr * 0.5},
            {"params": model.lineage_head.parameters(), "lr": lr},
            {"params": model.subtype_heads.parameters(),"lr": lr * 2.0},
        ]
    else:
        param_groups = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    subtype_counts = subtype_counts or [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    scheduler = _build_scheduler(optimizer, train_loader, epochs, warmup_ratio)

    history = []
    best_loss = float("inf")
    best_score = float("-inf")
    no_improve = 0
    start_epoch = 1

    if resume_path is not None:
        checkpoint = _load_checkpoint(resume_path, model, optimizer, scheduler)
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
                                 aux_immune_stromal_weight=aux_immune_stromal_weight,
                                 aux_focal_gamma=aux_focal_gamma,
                                 aux_tumour_stromal_weight=aux_tumour_stromal_weight,
                                 aux_tumour_stromal_focal_gamma=aux_tumour_stromal_focal_gamma)
        val_metrics = eval_epoch(
            model,
            val_loader,
            device,
            subtype_counts,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
            aux_fusion_threshold=aux_fusion_threshold,
            aux_tumour_stromal_fusion_threshold=aux_tumour_stromal_fusion_threshold,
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
        else:
            current_score = weighted_acc_score
        if best_criterion == "loss":
            improved = val_metrics["loss"] < best_loss
        else:
            improved = current_score > best_score

        saved_path = _save_last_checkpoint(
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
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
                "best_loss": best_loss,
                "best_score": best_score,
                "best_criterion": best_criterion,
            }, best_path)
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
