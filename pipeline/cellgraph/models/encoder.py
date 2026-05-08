"""Virchow2 / UNI2 / H-optimus-0 encoder wrapper for the cellgraph pipeline.

Key engineering points:

1. **N-channel input adapter** (RGB + binary masks).
   The pretrained patch_embed is a Conv2d(3 -> 1280, k=14, s=14). We replace it
   with a Conv2d(N -> 1280, k=14, s=14). The first 3 input channels are copied
   from the pretrained weight; the extra channels (target mask, neighbor mask,
   …) are zero-initialised so the encoder's initial behaviour exactly matches
   the original 3-channel forward — backbone SSL features are preserved.

2. **LoRA on last K blocks of attention qkv**.
   Reuses pipeline.e2e.models.lora.LoRALinear. We wrap the packed `qkv` Linear
   in each target block, exactly like the existing UNI/Virchow path.

3. **Local checkpoint loading**.
   When `pretrained_path` is given (e.g. /root/autodl-tmp/.../virchow2/),
   we build the timm architecture WITHOUT downloading weights, then load the
   safetensors file from the local directory. This avoids re-downloading on
   every training run after the first cache.

4. **Output shape contract**.
   forward_features returns (B, T, D) where T = 1 (CLS) + 4 (register) +
   patch_count, patch_count = (img_size // patch)^2. For Virchow2 224/14 → 256.
   Caller (ROI pool) must drop tokens [0:5] and reshape [:, 5:] to (B, gh, gw, D).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from pipeline.e2e.models.lora import LoRALinear


# ------------------------------------------------------------
# Backbone factory
# ------------------------------------------------------------

# Recipes for the supported pathology foundation backbones. Each entry has
#   timm_arch:    timm model name to construct
#   img_size, patch_size, embed_dim, depth, num_heads, mlp_ratio, init_values, reg_tokens
#   needs_swiglu: whether MLP layer should be SwiGLUPacked + SiLU
#   safetensor_filename: file inside `pretrained_path` to load
_BACKBONE_RECIPES = {
    "virchow2": dict(
        timm_arch="vit_huge_patch14_224",
        img_size=224, patch_size=14,
        embed_dim=1280, depth=32, num_heads=16,
        mlp_ratio=5.3375, init_values=1e-5, reg_tokens=4,
        needs_swiglu=True,
        hf_repo="paige-ai/Virchow2",
        safetensor_filename="model.safetensors",
        feature_dim=1280,
    ),
    "uni2": dict(
        timm_arch="vit_giant_patch14_224",
        img_size=224, patch_size=14,
        embed_dim=1536, depth=24, num_heads=24,
        mlp_ratio=2.66667, init_values=1e-5, reg_tokens=8,
        needs_swiglu=True,
        hf_repo="MahmoodLab/UNI2-h",
        safetensor_filename="model.safetensors",
        feature_dim=1536,
    ),
    "uni": dict(
        timm_arch="vit_large_patch16_224",
        img_size=224, patch_size=16,
        embed_dim=1024, depth=24, num_heads=16,
        mlp_ratio=4.0, init_values=1e-5, reg_tokens=0,
        needs_swiglu=False,
        hf_repo="MahmoodLab/UNI",
        safetensor_filename="pytorch_model.bin",
        feature_dim=1024,
    ),
}


def _build_timm_model(name: str, pretrained: bool):
    """Construct the timm architecture for `name` without/with downloading weights."""
    import timm
    cfg = _BACKBONE_RECIPES[name]
    kwargs = dict(
        pretrained=pretrained,
        img_size=cfg["img_size"], patch_size=cfg["patch_size"],
        init_values=cfg["init_values"],
        num_classes=0, embed_dim=cfg["embed_dim"], depth=cfg["depth"],
        num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"],
        reg_tokens=cfg["reg_tokens"], global_pool="",
    )
    if cfg["needs_swiglu"]:
        from timm.layers import SwiGLUPacked
        kwargs["mlp_layer"] = SwiGLUPacked
        kwargs["act_layer"] = nn.SiLU
    if pretrained:
        # Use timm's hf-hub: prefix to grab pretrained weights with the recipe.
        return timm.create_model(f"hf-hub:{cfg['hf_repo']}", **kwargs)
    return timm.create_model(cfg["timm_arch"], **kwargs)


def _load_local_weights(model: nn.Module, pretrained_path: Path, recipe: dict) -> None:
    """Load weights from a local HF download directory."""
    fname = recipe["safetensor_filename"]
    candidate = Path(pretrained_path) / fname
    if not candidate.exists():
        # Try a fallback common name.
        for alt in ("model.safetensors", "pytorch_model.bin", "model.bin"):
            if (Path(pretrained_path) / alt).exists():
                candidate = Path(pretrained_path) / alt
                break
        else:
            raise FileNotFoundError(
                f"No safetensors/bin file found in {pretrained_path}. "
                f"Expected one of {{{fname}, model.safetensors, pytorch_model.bin}}."
            )

    if candidate.suffix == ".safetensors":
        import safetensors.torch
        sd = safetensors.torch.load_file(str(candidate))
    else:
        sd = torch.load(str(candidate), map_location="cpu")
        if isinstance(sd, dict):
            for key in ("state_dict", "model_state", "model"):
                if key in sd and isinstance(sd[key], dict):
                    sd = sd[key]
                    break

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(
        f"[encoder] loaded local weights from {candidate.name}: "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    # We tolerate `head.*` etc. as missing (we set num_classes=0 so head is gone).
    # Hard-fail only on truly unexpected — those mean the architecture mismatched.
    if unexpected:
        bad = [k for k in unexpected if not k.startswith(("head.", "fc_norm."))]
        if bad:
            raise RuntimeError(
                f"Unexpected keys when loading {candidate.name}: {bad[:8]}{' ...' if len(bad) > 8 else ''}"
            )


# ------------------------------------------------------------
# N-channel input adapter
# ------------------------------------------------------------

def _expand_patch_embed_to_n_channels(model: nn.Module, n_in: int) -> None:
    """Replace patch_embed.proj with an N-channel Conv2d, copying RGB weights."""
    if n_in == 3:
        return
    if not hasattr(model, "patch_embed") or not hasattr(model.patch_embed, "proj"):
        raise RuntimeError(
            "Backbone has no `patch_embed.proj` attribute; cannot expand input channels."
        )
    old: nn.Conv2d = model.patch_embed.proj
    if old.in_channels == n_in:
        return
    new = nn.Conv2d(
        in_channels=n_in,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3].copy_(old.weight)        # RGB channels keep pretrained weights
        # Channels 3..n_in stay at zero → initial output equals 3-channel pretrained.
        if old.bias is not None and new.bias is not None:
            new.bias.copy_(old.bias)
    new = new.to(old.weight.device, dtype=old.weight.dtype)
    model.patch_embed.proj = new
    print(f"[encoder] patch_embed: 3 → {n_in} channels (extra channels zero-init)", flush=True)


# ------------------------------------------------------------
# Public Encoder module
# ------------------------------------------------------------

class CellEncoder(nn.Module):
    """Foundation encoder + N-channel input adapter + optional LoRA.

    Forward signature:
        forward(image_n_channel) -> (B, num_tokens, D)
    where `num_tokens = 1 (CLS) + reg_tokens + (img_size // patch_size)^2`.
    """

    def __init__(
        self,
        backbone_name: str = "virchow2",
        in_channels: int = 5,                  # 3 RGB + 1 target mask + 1 neighbor mask
        pretrained_path: Optional[Path] = None,
        download_pretrained: bool = False,
        lora_blocks: int = 4,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        if backbone_name not in _BACKBONE_RECIPES:
            raise ValueError(f"Unknown backbone {backbone_name!r}; "
                             f"choices: {list(_BACKBONE_RECIPES)}")
        self.backbone_name = backbone_name
        self.recipe = _BACKBONE_RECIPES[backbone_name]
        self.in_channels = int(in_channels)
        self.feature_dim = self.recipe["feature_dim"]
        self.num_skip_tokens = 1 + self.recipe["reg_tokens"]   # CLS + register tokens
        self.token_grid = self.recipe["img_size"] // self.recipe["patch_size"]

        # Step 1: build architecture (no weights yet if we're loading from disk).
        wants_download = (pretrained_path is None) and download_pretrained
        self.model = _build_timm_model(backbone_name, pretrained=wants_download)
        if pretrained_path is not None:
            _load_local_weights(self.model, Path(pretrained_path), self.recipe)

        # Step 2: expand input channels from 3 to in_channels.
        _expand_patch_embed_to_n_channels(self.model, self.in_channels)

        # Step 3: freeze base weights, then optionally apply LoRA.
        if freeze_backbone:
            for p in self.model.parameters():
                p.requires_grad_(False)
        # The (newly created) 4-channel patch_embed must train regardless of freeze,
        # otherwise the extra mask channels never learn anything useful.
        for p in self.model.patch_embed.parameters():
            p.requires_grad_(True)

        self.lora_blocks = int(lora_blocks)
        if self.lora_blocks > 0:
            self._apply_lora(rank=lora_rank, alpha=lora_alpha)

    def _apply_lora(self, rank: int, alpha: float) -> None:
        """Wrap qkv Linear in the last `lora_blocks` transformer blocks."""
        if not hasattr(self.model, "blocks"):
            raise RuntimeError("Backbone has no `.blocks` (timm ViT). Cannot apply LoRA.")
        target_blocks = self.model.blocks[-self.lora_blocks :]
        n_wrapped = 0
        for block in target_blocks:
            if hasattr(block, "attn") and hasattr(block.attn, "qkv") \
                    and isinstance(block.attn.qkv, nn.Linear):
                block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank, alpha=alpha)
                n_wrapped += 1
        n_lora_params = sum(
            p.numel() for n, p in self.named_parameters()
            if p.requires_grad and ("lora_A" in n or "lora_B" in n)
        )
        print(
            f"[encoder] LoRA: wrapped {n_wrapped} qkv Linear(s) "
            f"(rank={rank}, alpha={alpha}, trainable LoRA params: {n_lora_params:,})",
            flush=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns full token sequence (B, T, D)."""
        return self.model.forward_features(x)

    def split_tokens(self, tokens: torch.Tensor):
        """Split (B, T, D) into (cls, register, patch) parts.

        Returns:
            cls_token:    (B, D)
            reg_tokens:   (B, R, D)              R = self.recipe['reg_tokens']
            patch_tokens: (B, gh, gw, D)         gh = gw = self.token_grid
        """
        B, T, D = tokens.shape
        R = self.recipe["reg_tokens"]
        cls = tokens[:, 0]                                # (B, D)
        reg = tokens[:, 1:1 + R]                          # (B, R, D)
        patch = tokens[:, 1 + R :]                        # (B, gh*gw, D)
        gh = gw = self.token_grid
        if patch.shape[1] != gh * gw:
            raise RuntimeError(
                f"Patch token count {patch.shape[1]} != {gh*gw} "
                f"(token_grid={gh}); did img_size change?"
            )
        return cls, reg, patch.reshape(B, gh, gw, D).contiguous()


def list_supported_backbones():
    return list(_BACKBONE_RECIPES.keys())
