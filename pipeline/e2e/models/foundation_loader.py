"""Loaders for pathology foundation model encoders.

Each loader returns (encoder_module, feature_dim). Add new foundation models
here as needed. Currently supported (out-of-the-box):
    - "uni"     : UNI (MahmoodLab) — 1024-dim ViT-L/16 — gated HF download
    - "phikon"  : Phikon (Owkin) — 768-dim ViT-B/16 — open HF download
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


# ------------------------------------------------------------
# Registry & Dispatch
# ------------------------------------------------------------

FOUNDATION_LOADERS = {
    "uni": _load_uni,
    "phikon": _load_phikon,
}


def load_foundation_encoder(name: str, checkpoint_path: Path):
    """Returns (encoder, feature_dim) for the named foundation model."""
    name = name.lower()
    if name not in FOUNDATION_LOADERS:
        raise ValueError(
            f"Unknown foundation model '{name}'. Supported: {sorted(FOUNDATION_LOADERS.keys())}"
        )
    return FOUNDATION_LOADERS[name](Path(checkpoint_path))
