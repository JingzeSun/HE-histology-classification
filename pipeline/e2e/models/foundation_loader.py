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

def _load_uni(checkpoint_path):
    """UNI = ViT-Large/16 with init_values=1e-5, output 1024-dim CLS token.

    `checkpoint_path=None` builds the architecture skeleton with random
    weights (use when a downstream-trained state_dict will overwrite the
    backbone afterwards — saves the ~1 GB UNI base download).
    """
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
    if checkpoint_path is None:
        print("[uni] skeleton-only build (random init; expecting "
              "downstream state_dict to overwrite).", flush=True)
        return encoder, 1024
    sd = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    encoder.load_state_dict(sd, strict=True)
    return encoder, 1024


def _load_phikon(checkpoint_path):
    """Phikon = ViT-Base/16, 768-dim. Loadable via transformers.AutoModel.

    `checkpoint_path`:
        - Path to a local dir / HF repo id (e.g. "owkin/phikon"): load the
          base SSL weights via `AutoModel.from_pretrained`. **Required for
          training** so the backbone starts from the Phikon SSL prior.
        - `None`: build architecture skeleton via `ViTConfig` (random init).
          Use this when a downstream-trained ckpt will overwrite the
          backbone afterwards (app inference path). Saves the ~350 MB
          owkin/phikon snapshot download.
    """
    try:
        from transformers import AutoModel, ViTConfig, ViTModel
    except ImportError as exc:
        raise RuntimeError(
            "Phikon requires `transformers`. Install: pip install transformers"
        ) from exc

    if checkpoint_path is None:
        # Phikon's HF repo (owkin/phikon) defines a standard ViT-Base/16.
        # Building from ViTConfig produces an architecturally-identical
        # ViTModel; the trained ckpt's `backbone.hf.*` keys overwrite all
        # weights, so the random init is harmless.
        config = ViTConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="gelu",
            image_size=224,
            patch_size=16,
            num_channels=3,
            initializer_range=0.02,
            layer_norm_eps=1e-12,
            qkv_bias=True,
        )
        encoder_hf = ViTModel(config, add_pooling_layer=False)
        print("[phikon] skeleton-only build (random init; expecting "
              "downstream state_dict to overwrite).", flush=True)
    else:
        # Load Phikon SSL weights from a local dir or HF hub.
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


def _load_virchow2(checkpoint_path):
    """Virchow2 = ViT-H/14 with SwiGLU MLP, 4 register tokens, init_values=1e-5.

    `forward(x) -> (B, 1280)` returns the CLS token. (The Virchow2 model card
    additionally recommends concat[CLS, mean(patch_tokens)] = 2560-d for some
    downstream tasks; we keep CLS-only here so it's a drop-in replacement for
    Phikon's 768-d / UNI's 1024-d wrappers in the e2e pipeline.)

    `checkpoint_path`:
        - Path to a directory containing `model.safetensors` (or a direct
          `.safetensors` / `.bin` file): load the base SSL weights. **Required
          for training** so the backbone starts from the Virchow2 SSL prior.
        - `None`: build architecture skeleton only (random weights). Use this
          path when you're going to overwrite the backbone with a *fully
          trained* downstream checkpoint (e.g. inside the app loading a
          deployment ckpt that already contains the fine-tuned backbone).
          Saves ~5 GB of redundant download + load time.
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
        # dynamic_img_size=True lets the encoder accept inputs other than 224×224
        # (timm interpolates the pos_embed grid on the fly). No-op at 224; enables
        # 448-input retraining for the V2-specific resolution lever — ViT-H/14 is
        # information-bound at 224 (16×16=256 patch tokens) and gains substantially
        # at 448 (32×32=1024 tokens). Existing 224-trained ckpts still load.
        dynamic_img_size=True,
    )

    if checkpoint_path is None:
        # Skeleton-only build (random init). Caller will overwrite via a
        # downstream-trained state_dict (e.g. app inference path).
        print("[virchow2] skeleton-only build (random init; expecting "
              "downstream state_dict to overwrite).", flush=True)
    else:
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


def load_foundation_encoder(name: str, checkpoint_path):
    """Returns (encoder, feature_dim) for the named foundation model.

    `checkpoint_path` may be None to trigger the skeleton-only path
    (random init; caller is expected to overwrite via a downstream
    state_dict). See `_load_virchow2` etc. for per-model behaviour.
    """
    name = name.lower()
    if name not in FOUNDATION_LOADERS:
        raise ValueError(
            f"Unknown foundation model '{name}'. Supported: {sorted(FOUNDATION_LOADERS.keys())}"
        )
    if checkpoint_path is None:
        return FOUNDATION_LOADERS[name](None)
    # Preserve HF repo-id strings (e.g. "owkin/phikon"): wrapping them in
    # Path() rewrites the "/" to "\" on Windows, which makes
    # AutoModel.from_pretrained reject them as an invalid repo id. Only
    # convert to Path when the argument actually points at a local file/dir.
    arg = checkpoint_path
    if not isinstance(arg, Path):
        as_path = Path(arg)
        arg = as_path if as_path.exists() else checkpoint_path
    return FOUNDATION_LOADERS[name](arg)
