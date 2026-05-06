"""Hand-rolled LoRA for the foundation backbones (Step 1).

Why hand-rolled (instead of `peft`):
    - Avoids a new heavy dependency for one feature.
    - Gives us explicit control over which Linear layers get wrapped, which is
      important because Phikon and UNI expose attention modules differently.

Scope:
    - Phikon (HF AutoModel ViT): wrap `query` and `value` Linear in the last N
      transformer blocks. `key` is intentionally left frozen (LoRA-on-q/v is
      the standard recipe; LoRA-on-k contributes little but doubles cost).
    - UNI / timm-style ViT: `attn.qkv` is a single packed Linear of shape
      (3*d, d). We wrap the whole packed Linear (effectively LoRA on q+k+v),
      which is ~50% more trainable params than q/v-only but is the simplest
      correct option without manually slicing the packed weight.

Caller (run_train.py): after building the model with `freeze_backbone=True`,
call `apply_lora_to_foundation(model, ...)` BEFORE creating the optimizer.
The function flips `model.freeze_backbone = False` (so gradients flow), but
the original attention weights remain non-trainable inside `LoRALinear`.
"""
import math
from typing import List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Replaces an `nn.Linear` with `base(x) + (x A^T) B^T * (alpha/rank)`.

    Base weights are detached from the autograd graph (frozen). Only `lora_A`
    and `lora_B` are trainable. At init, `lora_B` is zero so the wrapper is a
    no-op — training begins from the base model's behaviour.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B left at zero → initial delta is zero → forward equals base.
        self.scaling = float(alpha) / float(rank)
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = (x @ self.lora_A.T) @ self.lora_B.T
        return self.base(x) + delta * self.scaling


def _wrap(module: nn.Module, attr: str, rank: int, alpha: float) -> bool:
    """Replace `module.<attr>` (must be nn.Linear) with a LoRALinear wrapper."""
    lin = getattr(module, attr, None)
    if not isinstance(lin, nn.Linear):
        return False
    setattr(module, attr, LoRALinear(lin, rank=rank, alpha=alpha))
    return True


def apply_lora_to_foundation(model, n_blocks: int, rank: int = 8, alpha: float = 16.0) -> int:
    """Wrap the last `n_blocks` attention layers with LoRA. Returns trainable param count.

    Side effects:
        - Sets `model.freeze_backbone = False` so backbone forward runs WITH grad
          (LoRA params would otherwise be detached). Base attention weights stay
          frozen via LoRALinear's own `requires_grad_(False)` on the base module.
    """
    if n_blocks <= 0:
        return 0

    backbone = model.backbone
    wrapped: List[str] = []

    # Phikon (HuggingFace ViT wrapped via _PhikonWrap.hf)
    if hasattr(backbone, "hf") and hasattr(getattr(backbone, "hf"), "encoder"):
        layers = backbone.hf.encoder.layer
        target_layers = layers[-n_blocks:]
        for i, layer in enumerate(target_layers, start=len(layers) - n_blocks):
            attn = layer.attention.attention
            if _wrap(attn, "query", rank, alpha):
                wrapped.append(f"phikon.layer[{i}].q")
            if _wrap(attn, "value", rank, alpha):
                wrapped.append(f"phikon.layer[{i}].v")

    # UNI / timm ViT (packed qkv)
    elif hasattr(backbone, "blocks"):
        target_blocks = backbone.blocks[-n_blocks:]
        for i, block in enumerate(target_blocks, start=len(backbone.blocks) - n_blocks):
            if _wrap(block.attn, "qkv", rank, alpha):
                wrapped.append(f"uni.block[{i}].qkv")

    else:
        raise RuntimeError(
            f"apply_lora_to_foundation: don't know how to find attention modules in "
            f"backbone of type {type(backbone).__name__}. Add a branch in lora.py."
        )

    if not wrapped:
        raise RuntimeError(
            f"apply_lora_to_foundation: walked the backbone but wrapped 0 modules; "
            f"target attention attribute names may have changed."
        )

    # Backbone forward must run WITH gradient now, otherwise LoRA params get
    # detached from the loss. Base weights still have requires_grad=False inside
    # each LoRALinear, so they receive no updates.
    if getattr(model, "freeze_backbone", False):
        model.freeze_backbone = False

    n_trainable = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and (".lora_A" in n or ".lora_B" in n)
    )
    print(
        f"LoRA: wrapped {len(wrapped)} attention Linear(s) in the last {n_blocks} block(s) "
        f"(rank={rank}, alpha={alpha}, trainable LoRA params: {n_trainable:,}).",
        flush=True,
    )
    return n_trainable
