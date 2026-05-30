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


def _warm_pyplot() -> None:
    """Import ``matplotlib.pyplot`` once, on a large-stack thread.

    ``pipeline.e2e.run_evaluation`` does ``import matplotlib.pyplot`` at module
    load (the app pulls it in only for a few checkpoint-introspection helpers).
    That import builds matplotlib's property docstrings with a deeply recursive
    regex, which overflows the smaller stack of a Streamlit script thread and
    surfaces as ``RuntimeError: internal error in regular expression engine`` on
    the very first model load (a later rerun succeeds because matplotlib is then
    cached). Importing pyplot here on a 64 MB-stack thread loads it into
    ``sys.modules`` cleanly, so the import inside ``run_evaluation`` becomes a
    no-op cache hit on every code path.
    """
    import sys
    import threading

    if "matplotlib.pyplot" in sys.modules:
        return

    def _imp() -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401

    prev = threading.stack_size()
    try:
        threading.stack_size(64 * 1024 * 1024)
        t = threading.Thread(target=_imp, name="warm-pyplot")
        t.start()
        t.join()
    except (ValueError, RuntimeError):
        pass
    finally:
        try:
            threading.stack_size(prev)
        except (ValueError, RuntimeError):
            pass

    # If the threaded import did not land (e.g. stack_size unsupported), fall
    # back to a direct import so behaviour is no worse than before.
    if "matplotlib.pyplot" not in sys.modules:
        import matplotlib.pyplot  # noqa: F401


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
#
# NOTE on Virchow2: paige-ai/Virchow2 is a *gated* HF repo. The first time the
# app needs to materialise it locally it will require an authenticated token
# (`huggingface-cli login` / `hf auth login`) AND the user must have accepted
# Virchow2's license at https://huggingface.co/paige-ai/Virchow2 . On the AutoDL
# server we used `pretrained/virchow2/` which `resolve_foundation_dir` checks
# before falling back to HF — a local mirror sidesteps the gating entirely.
_FOUNDATION_HF_IDS = {
    "phikon": "owkin/phikon",
    "uni": "MahmoodLab/UNI",
    "virchow2": "paige-ai/Virchow2",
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
    _warm_pyplot()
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

    # Skip the redundant base-weights download for inference: every deployed
    # foundation ckpt already contains the full fine-tuned backbone (the
    # `model.state_dict()` saved at training time covers backbone + LoRA +
    # heads, frozen-or-not). Passing `foundation_checkpoint=None` triggers
    # the foundation_loader's skeleton path (architecture + random init);
    # `_load_eval_weights(model, state, ...)` then overwrites every
    # parameter with the trained values.
    #
    # Cumulative savings on first-time-run:
    #     - Virchow2: ~5 GB
    #     - UNI:      ~1 GB
    #     - Phikon:   ~350 MB
    if foundation_name:
        foundation_checkpoint = None
        print(f"[model_loader] {foundation_name} skeleton mode "
              f"(skipping base download; trained ckpt has full backbone).",
              flush=True)
    else:
        foundation_checkpoint = None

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


_L2_TASK_SUBDIRS = {
    # find_sibling prefix → list of candidate subdir names (try in order).
    # Stagewise training writes British 'tumour'; Jianhao's HF upload uses
    # American 'tumor' — we accept both.
    "l2_tumor":   ("l2_tumour", "l2_tumour_subtype", "l2_tumor"),
    "l2_immune":  ("l2_immune", "l2_immune_subtype"),
    "l2_stromal": ("l2_stromal", "l2_stromal_subtype"),
}


def _find_stagewise_sibling(l1_path: Path, prefix: str) -> Path:
    """Resolve the L2 sibling for a given prefix across both stagewise layouts.

    Layout A (Jianhao flat .pth):
        saved_models/stagewise/l1_lineage_best_acc_model.pth
        saved_models/stagewise/l2_tumor_best_model.pth          ← sibling

    Layout B (subfolder, our spatial / phikon training output):
        saved_models/stagewise_spatial/l1_lineage/best_checkpoint.pt
        saved_models/stagewise_spatial/l2_tumour/best_checkpoint.pt   ← sibling
    """
    sib_dir = l1_path.parent

    # Layout A: glob `<prefix>_*.pth/.pt` in the L1's own directory.
    for ext in ("*.pth", "*.pt"):
        for p in sib_dir.glob(f"{prefix}_{ext}"):
            return p

    # Layout B: look in <grandparent>/<task>/best_checkpoint.pt for any of the
    # known task subdir spellings.
    grandparent = sib_dir.parent
    for subdir_name in _L2_TASK_SUBDIRS.get(prefix, ()):
        for cand_name in ("best_checkpoint.pt", "best_model.pth", "best_model.pt"):
            cand = grandparent / subdir_name / cand_name
            if cand.exists():
                return cand

    raise FileNotFoundError(
        f"Stagewise sibling not found. Tried\n"
        f"  Layout A: {prefix}_*.pth/.pt in {sib_dir}\n"
        f"  Layout B: {grandparent}/{{{','.join(_L2_TASK_SUBDIRS.get(prefix, ()))}}}/"
        f"{{best_checkpoint.pt, best_model.pth, best_model.pt}}"
    )


@_cache
def load_stagewise_quartet(l1_ckpt_path_str: str) -> dict:
    """Load the 4 stagewise checkpoints (L1 + 3 L2).

    Layout-agnostic — accepts both Jianhao's flat `.pth` files in a single
    directory and our subfolder `best_checkpoint.pt` files. Architecture is
    auto-detected from each ckpt's state_dict via
    `pipeline.stagewise.e2e_test._load_stagewise_model`, which already
    handles vanilla ResNet18 / `_ResNet18Spatial` / `_ResNet18L1Aux` /
    `StagewiseViT` / `_PhikonStagewise`.
    """
    from pipeline.stagewise.e2e_test import _load_stagewise_model

    l1_path = Path(l1_ckpt_path_str)
    splits_dir = PROJECT_ROOT / "pipeline" / "stagewise" / "splits"

    def _load(path: Path, task_hint: str):
        # _load_stagewise_model returns:
        # (model, class_names, task, backbone, spatial_dim, has_aux)
        model, *_ = _load_stagewise_model(path, DEVICE, task_hint, splits_dir)
        return model

    return {
        "l1":      _load(l1_path,                                          "l1_lineage"),
        "tumour":  _load(_find_stagewise_sibling(l1_path, "l2_tumor"),     "l2_tumour"),
        "immune":  _load(_find_stagewise_sibling(l1_path, "l2_immune"),    "l2_immune"),
        "stromal": _load(_find_stagewise_sibling(l1_path, "l2_stromal"),   "l2_stromal"),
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
