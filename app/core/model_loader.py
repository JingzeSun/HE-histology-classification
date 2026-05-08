"""Cached model loaders. Each checkpoint is loaded at most once per process.

Auto-detects architecture from the checkpoint state_dict, so registry entries
only need to point at a checkpoint (local or HF) — no need to remember
spatial_dim / lora_blocks / mlp_head per entry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import DEVICE, PROJECT_ROOT, SAVED_MODELS_ROOT
from .registry import ModelEntry


# Cache strategy:
#   - Inside Streamlit runtime (the app) → use st.cache_resource so the cache
#     survives across reruns and shows a spinner.
#   - Outside Streamlit (scripts like evaluate_cam_focus) → use stdlib
#     lru_cache. Streamlit's caching machinery silently no-ops without a
#     runtime, which made the eval script reload the model 200 times.
def _build_cache_decorator():
    try:
        import streamlit as st
        try:
            from streamlit.runtime import exists as _st_runtime_exists
            in_streamlit = bool(_st_runtime_exists())
        except Exception:
            in_streamlit = False
        if in_streamlit:
            return st.cache_resource(show_spinner="Loading model…")
    except ImportError:
        pass
    from functools import lru_cache
    return lru_cache(maxsize=None)


_cache = _build_cache_decorator()


# Where HF-pulled checkpoints get cached on disk
_HF_CACHE_DIR = SAVED_MODELS_ROOT / "_hf_cache"

# HF repo IDs for foundation-model encoder skeletons. The trained state_dict
# overrides these weights at load time, but the architecture skeleton has to
# come from somewhere.
_FOUNDATION_HF_IDS = {
    "phikon": "owkin/phikon",
    "uni": "MahmoodLab/UNI",
}


def _repo_dir(repo_id: str) -> Path:
    """Map "owkin/phikon" → <cache>/owkin--phikon (no slashes in dir name)."""
    return _HF_CACHE_DIR / repo_id.replace("/", "--")


@_cache
def resolve_ckpt(
    hf_repo: str | None,
    hf_filename: str | None,
    local_path_str: str,
    aux_filenames: tuple = (),
) -> str:
    """Return a usable local path. Pull from HF if local file missing.

    Uses `local_dir` (not `cache_dir`) to avoid the Windows symlink
    permission requirement (WinError 1314). Files are copied flat into
    `saved_models/_hf_cache/<owner>--<repo>/`.

    aux_filenames: companion files (e.g. stagewise's L2 ckpts) downloaded
    into the same local dir so sibling-glob loaders find them next to the
    main file.
    """
    local = Path(local_path_str)
    if local.exists():
        return str(local)
    if hf_repo and hf_filename:
        from huggingface_hub import hf_hub_download
        target_dir = _repo_dir(hf_repo)
        target_dir.mkdir(parents=True, exist_ok=True)
        main_path = hf_hub_download(
            repo_id=hf_repo,
            filename=hf_filename,
            local_dir=str(target_dir),
        )
        for aux in aux_filenames:
            hf_hub_download(repo_id=hf_repo, filename=aux, local_dir=str(target_dir))
        return main_path
    raise FileNotFoundError(
        f"No local file at {local} and no HF metadata on the registry entry."
    )


@_cache
def load_spatial_lookup(cbr_path_str: str | None = None) -> dict:
    """Build the 5-dim spatial-neighbourhood lookup once per process.

    Returns dict[cell_id → np.ndarray(5,)]. If cbr.csv is missing returns an
    empty dict — predictor falls back to zero-vector and the spatial path
    becomes a no-op (matches the 0.5878 image-only Phikon mode).

    Cached, so the multi-second cbr.csv parse only happens once.
    """
    if cbr_path_str is None:
        cbr_path = PROJECT_ROOT / "Data" / "metadata_code" / "cbr.csv"
    else:
        cbr_path = Path(cbr_path_str)
    if not cbr_path.exists():
        print(f"[model_loader] cbr.csv not found at {cbr_path}; spatial features disabled.",
              flush=True)
        return {}
    from pipeline.lib.spatial_features import build_spatial_feature_lookup
    print(f"[model_loader] Building spatial lookup from {cbr_path}...", flush=True)
    return build_spatial_feature_lookup(cbr_path)


def _looks_like_hf_snapshot(path: Path) -> bool:
    """Heuristic: a usable HF snapshot has config.json + at least one weight file."""
    if not path.is_dir():
        return False
    if not (path / "config.json").exists():
        return False
    return any(
        (path / fn).exists()
        for fn in ("pytorch_model.bin", "model.safetensors",
                   "tf_model.h5", "flax_model.msgpack")
    )


@_cache
def resolve_foundation_dir(foundation_name: str) -> str:
    """Return a local directory that holds the foundation encoder snapshot.

    Lookup order:
      1. `pretrained/<name>/` — server-side pre-downloaded directory used by
         training (`--foundation-checkpoint pretrained/phikon`). Avoids the HF
         round-trip when the user already has the snapshot locally.
      2. `_hf_cache/<owner>--<repo>/` — previously-downloaded snapshot.
      3. Fresh HF download via `snapshot_download` (one-time cost).

    Using `local_dir` (instead of HF's blobs+snapshots+symlinks cache layout)
    avoids the Windows symlink permission requirement and side-steps the path
    string mangling that transformers does when it receives a repo id with '/'.
    """
    # 1. Server-side pretrained directory (matches the training flag convention).
    pretrained_path = PROJECT_ROOT / "pretrained" / foundation_name
    if _looks_like_hf_snapshot(pretrained_path):
        print(f"[model_loader] Using local foundation snapshot: {pretrained_path}",
              flush=True)
        return str(pretrained_path)

    # 2 + 3. HF cache hit or fresh download.
    from huggingface_hub import snapshot_download
    repo_id = _FOUNDATION_HF_IDS[foundation_name]
    target_dir = _repo_dir(repo_id)
    if _looks_like_hf_snapshot(target_dir):
        print(f"[model_loader] Using HF cache: {target_dir}", flush=True)
        return str(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[model_loader] Downloading foundation snapshot {repo_id} → {target_dir}",
          flush=True)
    return snapshot_download(repo_id=repo_id, local_dir=str(target_dir))


@_cache
def load_e2e_from_ckpt(ckpt_path_str: str) -> Any:
    """Build an e2e hierarchical model and load weights, auto-detecting arch.

    The arch knobs (head_style, projection_depth, lora_blocks, spatial_dim,
    foundation_name, ...) are inferred directly from the checkpoint's
    state_dict via helpers already used by the offline evaluator. This means
    the app doesn't need to track training flags per-checkpoint.
    """
    from pipeline.e2e.models import create_model
    from pipeline.e2e.run_evaluation import (
        _detect_spatial_dim_from_checkpoint,
        _extract_state_dict,
        _infer_arch_knobs_from_state_dict,
        _infer_foundation_name_from_state_dict,
        _infer_head_from_state_dict,
        _infer_model_from_state_dict,
        _load_eval_weights,
    )

    payload = torch.load(ckpt_path_str, map_location=DEVICE)
    # Prefer EMA weights when present — the deployed Phikon numbers
    # (0.5878 image-only, 0.6118 with spatial) are post-EMA. Mirrors what
    # `pipeline/e2e/run_evaluation.py --use-ema` does.
    if isinstance(payload, dict) and "ema_state" in payload:
        state = payload["ema_state"]
        print("[model_loader] Loading EMA weights (ema_state).", flush=True)
    else:
        state = _extract_state_dict(payload)

    backbone_model = _infer_model_from_state_dict(state)   # "foundation"/"vit"/"resnet"/"mobilenet"
    foundation_name = (
        _infer_foundation_name_from_state_dict(state)
        if backbone_model == "foundation"
        else None
    )
    arch = _infer_arch_knobs_from_state_dict(state)
    spatial_dim = _detect_spatial_dim_from_checkpoint(state) or 0
    # `_infer_head_from_state_dict` returns "linear"/"mlp" for subtype heads.
    mlp_head = _infer_head_from_state_dict(state) == "mlp"

    foundation_checkpoint = (
        resolve_foundation_dir(foundation_name) if foundation_name else None
    )

    from .types import SUBTYPE_COUNTS

    model = create_model(
        model_name=backbone_model,
        foundation_name=foundation_name,
        foundation_checkpoint=foundation_checkpoint,
        num_lineages=3,
        subtype_counts=list(SUBTYPE_COUNTS),    # 13-class: [4, 4, 5]
        mlp_head=mlp_head,
        spatial_dim=spatial_dim,
        head_style=arch["head_style"],
        projection_depth=arch["projection_depth"],
        spatial_late_dim=arch["spatial_late_dim"],
        lineage_adapter_dim=arch["lineage_adapter_dim"],
    )

    # LoRA modules (if any) must be inserted before load_state_dict so the
    # checkpoint's lora_A/lora_B keys land on real parameters.
    if arch["lora_blocks"] > 0 and backbone_model == "foundation":
        from pipeline.e2e.models.lora import apply_lora_to_foundation
        apply_lora_to_foundation(
            model,
            n_blocks=arch["lora_blocks"],
            rank=arch["lora_rank"],
            alpha=16.0,    # training default; not stored in state_dict
        )

    _load_eval_weights(model, state, Path(ckpt_path_str))
    model.eval().to(DEVICE)
    return model


def _build_stagewise_resnet18(num_classes: int):
    """Vanilla torchvision ResNet18 with the final fc swapped to num_classes.

    Matches the layout Jianhao trained: no `backbone.` prefix, no projection,
    just `conv1` ... `layer4.X.X.X` ... `fc.{weight,bias}`.
    """
    import torch.nn as nn
    import torchvision.models as tv_models

    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@_cache
def load_stagewise_quartet(l1_ckpt_path_str: str) -> dict:
    """Load the 4 stagewise checkpoints (L1 + 3 L2) sitting in one directory.

    Convention (matches Jianhao's upload):
        <dir>/l1_lineage_*.pth   ← 3-class lineage head (path passed in)
        <dir>/l2_tumor_*.pth     ← 4-class tumour subtypes (US spelling!)
        <dir>/l2_immune_*.pth    ← 4-class immune subtypes (13-class schema)
        <dir>/l2_stromal_*.pth   ← 5-class stromal subtypes

    Architecture auto-detected from the state_dict keys:
      - top-level `fc.weight` + `conv1.weight`  → vanilla torchvision ResNet18
      - top-level `classifier.weight` + `backbone.*` → StagewiseViT (project's own)
    """
    l1_path = Path(l1_ckpt_path_str)
    sib_dir = l1_path.parent

    def _find_sibling(prefix: str) -> Path:
        for ext in ("*.pth", "*.pt"):
            for p in sib_dir.glob(f"{prefix}_{ext}"):
                return p
        raise FileNotFoundError(
            f"Stagewise sibling not found: expected {prefix}_*.pth/.pt in {sib_dir}"
        )

    def _extract_sd(payload):
        if isinstance(payload, dict):
            for key in ("model_state_dict", "state_dict", "model_state", "model"):
                if key in payload and isinstance(payload[key], dict):
                    return payload[key]
        return payload

    def _load_one(path: Path) -> Any:
        sd = _extract_sd(torch.load(path, map_location=DEVICE))

        # Vanilla torchvision ResNet18 (Jianhao): top-level fc.weight + conv1.weight
        if "fc.weight" in sd and "conv1.weight" in sd:
            num_classes = int(sd["fc.weight"].shape[0])
            model = _build_stagewise_resnet18(num_classes)
            model.load_state_dict(sd, strict=True)
            return model.eval().to(DEVICE)

        # Project's StagewiseViT: classifier.weight + backbone.*
        if "classifier.weight" in sd:
            from pipeline.stagewise.model import create_stagewise_model
            num_classes = int(sd["classifier.weight"].shape[0])
            # Jianhao's create_stagewise_model defaults to ResNet18; we land
            # in this branch only when the ckpt is the older StagewiseViT
            # (classifier.weight pattern), so force backbone="vit".
            model = create_stagewise_model(num_classes=num_classes, backbone="vit")
            model.load_state_dict(sd, strict=True)
            return model.eval().to(DEVICE)

        raise ValueError(
            f"Unrecognised stagewise ckpt format in {path}. "
            f"Expected either vanilla torchvision ResNet18 (fc.weight) or "
            f"StagewiseViT (classifier.weight). Top keys: {list(sd.keys())[:5]}"
        )

    return {
        "l1": _load_one(l1_path),                            # (B, 3)
        "tumour": _load_one(_find_sibling("l2_tumor")),      # (B, 4)
        "immune": _load_one(_find_sibling("l2_immune")),     # (B, 4)
        "stromal": _load_one(_find_sibling("l2_stromal")),   # (B, 5)
    }


@_cache
def load_flat_from_ckpt(ckpt_path_str: str) -> Any:
    """Load the flat-13 ViT model. Accepts both wrapped checkpoints (full
    training payload with optimizer state) and raw torchvision-style state
    dicts. Builds a `StagewiseViT(num_classes=13)`."""
    from pipeline.stagewise.model import create_stagewise_model
    from .types import NUM_SUBTYPES

    payload = torch.load(ckpt_path_str, map_location=DEVICE)
    if isinstance(payload, dict):
        for key in ("model_state_dict", "model_state", "state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                state_dict = payload[key]
                break
        else:
            state_dict = payload
    else:
        state_dict = payload

    model = create_stagewise_model(num_classes=NUM_SUBTYPES, backbone="vit")
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(DEVICE)
    return model


def load_for_entry(entry: ModelEntry):
    """Pick the right loader for this entry's pipeline.

    Lookup order:
      1. Primary `ckpt_path` if it exists (HF cache layout).
      2. Any `ckpt_path_alternatives` that exist (e.g. server training-output
         paths that don't match the HF cache subdir naming).
      3. Fall through to `resolve_ckpt` which downloads from HF if needed.
    """
    if not entry.available:
        raise FileNotFoundError(f"Checkpoint missing: {entry.ckpt_path}")

    local = entry.resolve_local_path()
    if local is not None:
        # Skip HF entirely — server-side / locally-cached path wins.
        ckpt = str(local)
    else:
        ckpt = resolve_ckpt(
            entry.hf_repo,
            entry.hf_filename,
            str(entry.ckpt_path),
            aux_filenames=entry.hf_aux_filenames,
        )
    if entry.pipeline == "e2e":
        return load_e2e_from_ckpt(ckpt)
    if entry.pipeline == "stagewise":
        return load_stagewise_quartet(ckpt)
    if entry.pipeline == "flat":
        return load_flat_from_ckpt(ckpt)
    raise NotImplementedError(f"Loader for {entry.pipeline} not implemented yet")
