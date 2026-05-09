"""Loaders for pathology foundation model encoders.

Each loader returns (encoder_module, feature_dim). Add new foundation models
here as needed. Currently supported (out-of-the-box):
    - "uni"     : UNI (MahmoodLab) — 1024-dim ViT-L/16 — gated HF download
    - "phikon"  : Phikon (Owkin) — 768-dim ViT-B/16 — open HF download
    - "virchow2": Virchow2 (Paige) — 1280-dim ViT-H/14 with SwiGLU + 4 register
                  tokens — gated HF download (paige-ai/Virchow2)
    - "ctranspath" : CTransPath — 768-dim Swin-T (custom timm setup)

For all of these, you must:
    1. Download weights via huggingface-cli or directly.
    2. Pass the weights path via --foundation-checkpoint.
    3. Have the matching `timm` (and optionally `transformers`) installed.

This module is INTENTIONALLY isolated from the rest of the training pipeline:
nothing imports it eagerly, so missing optional deps (timm, transformers)
will not break the standard ImageNet-pretrained ViT/ResNet/MobileNet runs.
"""
from pathlib import Path


# ------------------------------------------------------------
# Per-Model Loaders
# ------------------------------------------------------------

def _load_uni(checkpoint_path: Path):
    """UNI = ViT-Large/16 with init_values=1e-5, output 1024-dim CLS token."""
    try:
        import timm
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "UNI requires `timm` and `torch`. Install: pip install timm"
        ) from exc

    encoder = timm.create_model(
        "vit_large_patch16_224",
        pretrained=False,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
    )
    sd = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    encoder.load_state_dict(sd, strict=True)
    return encoder, 1024


def _load_phikon(checkpoint_path: Path):
    """Phikon = ViT-Base/16, 768-dim. Loadable via transformers.AutoModel."""
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "Phikon requires `transformers`. Install: pip install transformers"
        ) from exc

    # Phikon weights can be loaded either from a local dir or from HF hub
    encoder_hf = AutoModel.from_pretrained(str(checkpoint_path), trust_remote_code=False)

    # Wrap to expose forward(x) -> (B, 768)
    import torch.nn as nn

    class _PhikonWrap(nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf = hf_model

        def forward(self, x):
            out = self.hf(pixel_values=x)
            # last_hidden_state[:, 0] is the CLS token
            return out.last_hidden_state[:, 0]

    return _PhikonWrap(encoder_hf), 768


def _load_virchow2(checkpoint_path: Path):
    """Virchow2 = ViT-H/14 with SwiGLU MLP, 4 register tokens, init_values=1e-5.

    `forward(x) -> (B, 1280)` returns the CLS token. (The Virchow2 model card
    additionally recommends concat[CLS, mean(patch_tokens)] = 2560-d for some
    downstream tasks; we keep CLS-only here so it's a drop-in replacement for
    Phikon's 768-d / UNI's 1024-d wrappers in the e2e pipeline.)

    `checkpoint_path` may be either a directory containing `model.safetensors`
    (the layout produced by `huggingface-cli download paige-ai/Virchow2 --local-dir`)
    or a direct path to that file.
    """
    try:
        import timm
        import torch
        import torch.nn as nn
        from timm.layers import SwiGLUPacked
    except ImportError as exc:
        raise RuntimeError(
            "Virchow2 requires `timm>=1.0` and `torch`. Install: pip install -U timm"
        ) from exc

    encoder = timm.create_model(
        "vit_huge_patch14_224",
        pretrained=False,
        img_size=224, patch_size=14, init_values=1e-5,
        num_classes=0,
        embed_dim=1280, depth=32, num_heads=16,
        mlp_ratio=5.3375, reg_tokens=4, global_pool="",
        mlp_layer=SwiGLUPacked, act_layer=nn.SiLU,
    )

    cp = Path(checkpoint_path)
    if cp.is_dir():
        for fn in ("model.safetensors", "pytorch_model.bin"):
            if (cp / fn).exists():
                cp = cp / fn
                break
    if not cp.exists():
        raise FileNotFoundError(
            f"Virchow2 checkpoint not found: {checkpoint_path} "
            f"(expected a directory with model.safetensors or a direct file path)"
        )

    if cp.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(cp))
    else:
        sd = torch.load(str(cp), map_location="cpu")
        if isinstance(sd, dict):
            for key in ("state_dict", "model_state", "model"):
                if key in sd and isinstance(sd[key], dict):
                    sd = sd[key]
                    break

    missing, unexpected = encoder.load_state_dict(sd, strict=False)
    bad_unexpected = [k for k in unexpected if not k.startswith(("head.", "fc_norm."))]
    if bad_unexpected:
        raise RuntimeError(
            f"Virchow2 unexpected keys: {bad_unexpected[:8]}"
            f"{' ...' if len(bad_unexpected) > 8 else ''}"
        )
    print(
        f"[virchow2] loaded {cp.name}: missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )

    class _Virchow2Wrap(nn.Module):
        """Wrap Virchow2 to expose `(B, 3, H, W) -> (B, 1280)` plus `.blocks`
        so the existing UNI-style LoRA path in pipeline/e2e/models/lora.py
        finds the qkv linears for the last N transformer blocks unchanged.

        IMPORTANT: `blocks` is exposed as a *property* (not an attribute)
        so PyTorch does not register it as a separate submodule — that
        would cause every parameter to appear under TWO state_dict keys
        and break load_state_dict. The single registration goes through
        `self.model`, yielding keys like `backbone.model.cls_token` /
        `backbone.model.blocks.<i>.attn.qkv.weight`, which also
        unambiguously identifies the checkpoint as Virchow2 (vs UNI's
        flat `backbone.cls_token` keys).
        """

        def __init__(self, model):
            super().__init__()
            self.model = model

        @property
        def blocks(self):
            return self.model.blocks

        def forward(self, x):
            tokens = self.model.forward_features(x)   # (B, 1+R+gh*gw, 1280)
            return tokens[:, 0]                         # CLS

    return _Virchow2Wrap(encoder), 1280


# ------------------------------------------------------------
# Registry & Dispatch
# ------------------------------------------------------------

FOUNDATION_LOADERS = {
    "uni": _load_uni,
    "phikon": _load_phikon,
    "virchow2": _load_virchow2,
}


def load_foundation_encoder(name: str, checkpoint_path: Path):
    """Returns (encoder, feature_dim) for the named foundation model."""
    name = name.lower()
    if name not in FOUNDATION_LOADERS:
        raise ValueError(
            f"Unknown foundation model '{name}'. Supported: {sorted(FOUNDATION_LOADERS.keys())}"
        )
    return FOUNDATION_LOADERS[name](Path(checkpoint_path))
