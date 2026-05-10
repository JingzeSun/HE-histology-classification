"""Attention rollout for ViT-based models (Abnar & Zuidema, ACL 2020).

Score-CAM and Grad-CAM operate on (C, H, W) feature maps and produce
near-uniform heat when targeted at a ViT's patch-embed layer (the only
spatially-shaped intermediate). To get a meaningful "where does the model
attend?" map for ViT, we need attention information from the deep
transformer blocks — but those output (B, seq, dim) tokens, not spatial
maps.

Attention rollout solves this by:
    1. capturing per-layer attention probabilities A_l ∈ (B, heads, seq, seq);
    2. fusing heads (mean by default);
    3. accounting for the residual connection: A'_l = (A_l + I) / 2,
       renormalised so each row sums to 1;
    4. multiplying through layers to get the cumulative attention flow:
       A_total = A'_L · A'_{L-1} · … · A'_1;
    5. taking the CLS-to-patch row, reshaping (seq-1) → (grid, grid) →
       upsampling to (224, 224).

Supported backbones (detected automatically):
    - Phikon (HF AutoModel-wrapped via _PhikonWrap.hf) — captured via
      ``hf(pixel_values=x, output_attentions=True)``.
    - Torchvision ViT-B/16 (e.g. StagewiseViT.backbone) — captured by
      temporarily monkey-patching each ``EncoderBlock.forward`` so its
      ``MultiheadAttention`` is called with ``need_weights=True``.

Usage:
    cam, target_idx = attention_rollout(model, x, target_index=None)
    # cam: (224, 224) float32 in [0, 1]
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Backbone detection
# ---------------------------------------------------------------------------

def _detect_vit_kind(model) -> str:
    """Return 'phikon' / 'torchvision_vit' / 'timm' / raise."""
    if hasattr(model, "backbone"):
        bb = model.backbone
        if hasattr(bb, "hf") and hasattr(bb.hf, "encoder"):
            return "phikon"
        if hasattr(bb, "encoder") and hasattr(bb.encoder, "layers"):
            return "torchvision_vit"
        # timm-style ViT: UNI (raw timm) or Virchow2 (_Virchow2Wrap exposing .model).
        # Both have .blocks ModuleList where each block has .attn.qkv (packed).
        timm_root = _timm_root(bb)
        if timm_root is not None:
            return "timm"
    raise ValueError(
        f"Cannot identify ViT-style backbone for attention rollout. "
        f"Model type: {type(model).__name__}; "
        f"backbone: {type(getattr(model, 'backbone', None)).__name__}"
    )


def _timm_root(backbone):
    """Return the underlying timm ViT module (with iterable .blocks), or None.

    timm wraps blocks in `nn.Sequential` (not ModuleList) — we accept either,
    plus any other indexable container of transformer blocks.
    """
    import torch.nn as nn

    def _has_iterable_blocks(m):
        blocks = getattr(m, "blocks", None)
        if blocks is None:
            return False
        if isinstance(blocks, (nn.ModuleList, nn.Sequential)):
            return len(blocks) > 0
        # Last-resort duck check: anything iterable containing nn.Modules.
        try:
            return any(isinstance(b, nn.Module) for b in blocks)
        except TypeError:
            return False

    # Virchow2's _Virchow2Wrap exposes the timm model under `.model`.
    if hasattr(backbone, "model") and _has_iterable_blocks(backbone.model):
        return backbone.model
    # UNI / raw timm ViT: backbone is the timm model directly.
    if _has_iterable_blocks(backbone):
        return backbone
    return None


def _timm_num_skip_tokens(timm_root) -> int:
    """1 (CLS) + num_register_tokens. Virchow2 has 4 register tokens, UNI has 0."""
    reg = getattr(timm_root, "reg_token", None)
    return 1 + int(reg.shape[1]) if reg is not None else 1


# ---------------------------------------------------------------------------
# Per-backbone attention capture
# ---------------------------------------------------------------------------

def _phikon_attentions(model, x: torch.Tensor) -> List[torch.Tensor]:
    """For Phikon: capture attention probabilities **manually** by computing
    softmax(Q·Kᵀ / √d) inside a forward pre-hook on each self-attention block.

    Why manual instead of relying on ``output_attentions=True``:
        Newer ``transformers`` versions default to SDPA (PyTorch's
        ``scaled_dot_product_attention``) which does NOT return attention
        weights even when ``output_attentions=True`` is passed — it just
        emits a warning and silently sets the attentions to None. Eager
        attention mode would work but switching the backend per-layer is
        version-specific. Computing Q·Kᵀ softmax ourselves with the layer's
        own ``query`` and ``key`` projections is robust regardless of
        attention backend, and naturally includes any LoRA modulation
        because the projections themselves are LoRA-wrapped.
    """
    import math

    hf = model.backbone.hf
    if not hasattr(hf, "encoder") or not hasattr(hf.encoder, "layer"):
        raise RuntimeError(
            "Phikon HF model does not expose .encoder.layer; cannot install "
            "attention-rollout hooks."
        )

    captured: List[torch.Tensor] = []
    handles = []

    def make_capture_hook(attn_module):
        # Resolve head config defensively — names vary across transformers
        # versions (some have `num_attention_heads`, some `num_heads`, etc.).
        num_heads = getattr(attn_module, "num_attention_heads",
                            getattr(attn_module, "num_heads", None))
        head_dim = getattr(attn_module, "attention_head_size",
                           getattr(attn_module, "head_dim", None))
        if num_heads is None or head_dim is None:
            raise RuntimeError(
                f"Cannot resolve head config on {type(attn_module).__name__}. "
                f"Available attrs: {[a for a in dir(attn_module) if 'head' in a.lower()]}"
            )
        scale = math.sqrt(head_dim)

        def hook(module, inputs):
            # `inputs[0]` is hidden_states (B, N, hidden_dim).
            hidden_states = inputs[0]
            B, N, _ = hidden_states.shape
            # Layer's own (LoRA-wrapped) Q, K projections; reshape into heads
            # manually to avoid relying on HF helper method names that have
            # changed between transformers versions.
            q = attn_module.query(hidden_states).view(B, N, num_heads, head_dim).transpose(1, 2)
            k = attn_module.key(hidden_states).view(B, N, num_heads, head_dim).transpose(1, 2)
            # (B, H, N, N)
            attn_scores = (q @ k.transpose(-2, -1)) / scale
            attn_probs = torch.softmax(attn_scores, dim=-1)
            captured.append(attn_probs.detach())
        return hook

    for layer in hf.encoder.layer:
        attn_module = layer.attention.attention
        handles.append(attn_module.register_forward_pre_hook(make_capture_hook(attn_module)))

    try:
        with torch.no_grad():
            _ = model(x)   # full forward triggers every layer
    finally:
        for h in handles:
            h.remove()

    if not captured:
        raise RuntimeError(
            "Attention rollout: no attention probs captured from Phikon. "
            "Pre-hooks did not fire — check model.backbone.hf.encoder.layer."
        )
    return captured


def _torchvision_attentions(model, x: torch.Tensor) -> List[torch.Tensor]:
    """Capture attention weights for each torchvision ``EncoderBlock`` by
    monkey-patching its forward to call ``self_attention`` with
    ``need_weights=True``. Restored on exit so the model is unchanged.
    """
    backbone = model.backbone
    captured: List[torch.Tensor] = []
    originals: List[callable] = []

    for block in backbone.encoder.layers:
        originals.append(block.forward)

        def make_patched(blk):
            def patched(input):
                xx = blk.ln_1(input)
                attn_out, attn_w = blk.self_attention(
                    xx, xx, xx,
                    need_weights=True,
                    average_attn_weights=False,
                )
                captured.append(attn_w.detach())
                attn_out = blk.dropout(attn_out)
                xx = attn_out + input
                yy = blk.ln_2(xx)
                yy = blk.mlp(yy)
                return xx + yy
            return patched

        block.forward = make_patched(block)

    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for block, orig in zip(backbone.encoder.layers, originals):
            block.forward = orig

    return captured


def _timm_attentions(model, x: torch.Tensor) -> List[torch.Tensor]:
    """For timm-style ViT (UNI / Virchow2): pre-hook each `block.attn`,
    recompute Q · Kᵀ / √d ourselves so the result is independent of the
    fast-path attention backend (SDPA / Flash) which doesn't expose weights.

    Notes:
    - Each block's `attn.qkv` is a *packed* Linear(d → 3d). On Virchow2 with
      LoRA wrapping, qkv is a `LoRALinear(base=Linear, lora_A, lora_B)` whose
      forward already includes the LoRA delta — so calling `attn.qkv(x)`
      from the hook gives us LoRA-modulated activations.
    - The capture is computationally redundant (the actual attention forward
      will recompute qkv), but with `torch.no_grad()` outside this is fine
      for inference / a few seconds of overhead per CAM.
    """
    bb = model.backbone
    timm_root = _timm_root(bb)
    if timm_root is None:
        raise RuntimeError(
            f"timm ViT root not found on backbone {type(bb).__name__}; "
            f"cannot install attention-rollout hooks."
        )

    captured: List[torch.Tensor] = []
    handles = []

    def make_capture_hook(attn_module):
        # Resolve head config — timm uses `num_heads` and `head_dim`.
        num_heads = int(getattr(attn_module, "num_heads"))
        head_dim = int(getattr(attn_module, "head_dim",
                              attn_module.qkv.out_features // (3 * num_heads)))
        scale = head_dim ** -0.5

        def hook(_module, args):
            xx = args[0]                                         # (B, N, C)
            B, N, _C = xx.shape
            qkv = attn_module.qkv(xx).reshape(B, N, 3, num_heads, head_dim
                                              ).permute(2, 0, 3, 1, 4)
            q, k, _v = qkv.unbind(0)                             # (B, h, N, head_dim)
            attn_scores = (q @ k.transpose(-2, -1)) * scale
            attn_probs = torch.softmax(attn_scores, dim=-1)
            captured.append(attn_probs.detach())
            return None

        return hook

    for block in timm_root.blocks:
        if not hasattr(block, "attn") or not hasattr(block.attn, "qkv"):
            continue
        handles.append(block.attn.register_forward_pre_hook(
            make_capture_hook(block.attn), with_kwargs=False,
        ))

    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()

    if not captured:
        raise RuntimeError(
            "timm attention pre-hooks did not fire — check `backbone.model.blocks` "
            "(Virchow2 wrap) or `backbone.blocks` (raw timm) layout."
        )
    return captured


# ---------------------------------------------------------------------------
# Rollout math
# ---------------------------------------------------------------------------

def _compute_rollout(attentions: List[torch.Tensor],
                     head_fusion: str = "mean",
                     discard_ratio: float = 0.0) -> torch.Tensor:
    """Multiply residual-corrected per-layer attention matrices.

    Args:
        attentions: list of (B, num_heads, seq, seq), one per layer.
        head_fusion: 'mean' / 'max' / 'min' over heads.
        discard_ratio: zero out the lowest-magnitude attention entries at each
            layer before rolling out. 0.0 = vanilla rollout (Abnar & Zuidema
            2020). 0.9 = keep only the top-10% attention edges per row, treat
            the rest as noise (Chefer et al. 2021 sharpening trick). Common
            values: 0.0, 0.5, 0.9.

    Returns:
        (B, seq, seq) — cumulative attention flow.
    """
    fused: List[torch.Tensor] = []
    for attn in attentions:
        if head_fusion == "mean":
            fused.append(attn.mean(dim=1))
        elif head_fusion == "max":
            fused.append(attn.max(dim=1).values)
        elif head_fusion == "min":
            fused.append(attn.min(dim=1).values)
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

    B, seq, _ = fused[0].shape
    I = torch.eye(seq, device=fused[0].device, dtype=fused[0].dtype)
    result = I.unsqueeze(0).expand(B, -1, -1).clone()

    for f in fused:
        if 0.0 < discard_ratio < 1.0:
            # Per-row top-k retention: keep top (1 - discard_ratio) entries,
            # zero the rest. Always preserve the diagonal so the residual
            # path isn't accidentally zeroed.
            flat = f.reshape(B * seq, seq)
            k = max(1, int(round(seq * (1.0 - discard_ratio))))
            _, top_idx = flat.topk(k, dim=-1)
            mask = torch.zeros_like(flat)
            mask.scatter_(-1, top_idx, 1.0)
            mask = mask.reshape(B, seq, seq)
            # Always keep diagonal.
            diag_mask = I.unsqueeze(0).expand(B, -1, -1)
            mask = torch.maximum(mask, diag_mask)
            f = f * mask

        a = (f + I) / 2.0
        a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        result = a @ result
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def attention_rollout(model, x: torch.Tensor,
                      target_index: Optional[int] = None,
                      head_fusion: str = "mean",
                      discard_ratio: float = 0.9) -> Tuple[np.ndarray, int]:
    """Compute attention-rollout heat map for a ViT-based model.

    Note: rollout is class-agnostic — it shows which patches the CLS token
    attends to overall, regardless of target class. ``target_index`` is
    accepted only for API compatibility with Score-/Grad-CAM and is computed
    from the model's prediction if None.

    Args:
        head_fusion: how to fuse heads — 'mean' / 'max' / 'min'. 'max'
            highlights the most-attended patch per layer; 'mean' is the
            standard.
        discard_ratio: 0.0 = vanilla Abnar 2020 rollout. 0.9 (default)
            applies Chefer 2021 sharpening — keep top 10% attention edges
            per row, zero the rest before rolling out. Mean focus rate
            usually 2-3× higher than vanilla.

    Returns:
        cam: (224, 224) float32 in [0, 1]
        target_index: int, the predicted (or supplied) class index.
    """
    kind = _detect_vit_kind(model)
    if kind == "phikon":
        attentions = _phikon_attentions(model, x)
        num_skip = 1                                  # CLS only
    elif kind == "torchvision_vit":
        attentions = _torchvision_attentions(model, x)
        num_skip = 1
    elif kind == "timm":
        attentions = _timm_attentions(model, x)
        # Virchow2 has 4 register tokens (1 + 4 = skip 5 leading tokens to
        # get just the patch grid). UNI has 0 register tokens.
        num_skip = _timm_num_skip_tokens(_timm_root(model.backbone))
    else:
        raise RuntimeError(f"Unknown ViT kind: {kind}")

    rollout = _compute_rollout(attentions, head_fusion=head_fusion,
                               discard_ratio=discard_ratio)
    # Drop CLS + register-token rows from sample 0:
    cls_to_patch = rollout[0, 0, num_skip:]
    seq_len = int(cls_to_patch.numel())
    grid_size = int(round(seq_len ** 0.5))
    if grid_size * grid_size != seq_len:
        raise RuntimeError(
            f"Patch grid not square: seq-{num_skip}={seq_len} (expected "
            f"14×14=196 for ViT-B/16, 16×16=256 for ViT-H/14 + 4 reg)."
        )

    patch_grid = cls_to_patch.reshape(1, 1, grid_size, grid_size).float()
    cam_t = F.interpolate(patch_grid, size=(224, 224),
                          mode="bilinear", align_corners=False).squeeze()
    cam = cam_t.cpu().numpy()

    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin)
    else:
        cam = np.zeros_like(cam)
    cam = cam.astype(np.float32)

    if target_index is None:
        with torch.no_grad():
            output = model(x)
            logits = output["lineage"] if isinstance(output, dict) else output
            target_index = int(torch.argmax(logits, dim=1)[0])

    return cam, int(target_index)
