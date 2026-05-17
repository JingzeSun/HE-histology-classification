"""
Stagewise Pipeline — Step 3: chained L1 → L2 evaluation
=======================================================

Adapted from Jianhao's `w5_SampleAnalysis/e2e_test.py`. The output layout
intentionally **mirrors** `pipeline/e2e/run_evaluation.py` so the stagewise
numbers can be dropped into the same comparison tables (flat v2 vs e2e v3
vs e2e v4 vs **stagewise** in `results/FLAT_V2_vs_E2E_V3_COMPARISON.md`).

What it produces (under `--save-dir`):

  evaluation_summary.txt           — same field layout as e2e
  confusion_lineage.png            — 3×3 lineage confusion
  confusion_subtype_<lineage>.png  — per-lineage subtype confusion (×3)
  metrics_summary.png              — bar chart of headline metrics
  reliability_diagram.png          — calibration plot
  subtype_per_class.png            — precision/recall/F1 per subtype
  lineage_breakdown_<lineage>.png  — predicted-lineage stacked bars (×3)
  lineage_subtype_breakdown_<lineage>.png — per-lineage F1+Acc bars (×3)

Optional `--calibrate` mode (Jianhao's L1 bias search) — picks an additive
log-prior on the L1 logits that maximises a chosen val metric, then applies
it at test time. Reports the calibrated bias in evaluation_summary.txt.

Jianhao's final submission defaults are also built in:
  - soft routing
  - calibration target = hierarchical_accuracy
  - fine Immune/Stromal bias search in [-1.25, -0.55] step 0.02
  - optional raw ResNet18 checkpoint overrides for old best .pth files

Usage:
  # plain evaluation on test set
  python -m pipeline.stagewise.e2e_test \
      --model-dir saved_models/stagewise \
      --save-dir results/stagewise/e2e_test

  # with L1 calibration (search bias on val first, then evaluate test)
  python -m pipeline.stagewise.e2e_test \
      --model-dir saved_models/stagewise \
      --save-dir results/stagewise/e2e_test_calibrated \
      --calibrate --target hierarchical_accuracy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make `pipeline` importable as a top-level package.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix as sk_confusion_matrix,
    f1_score, recall_score, accuracy_score,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.evaluation.metrics import (  # noqa: E402
    compute_lineage_metrics,
    compute_subtype_metrics,
    expected_calibration_error,
    hierarchical_accuracy_result,
    top_k_accuracy,
    softmax as np_softmax,
)
from pipeline.lib.evaluation.visualization import (  # noqa: E402
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from pipeline.lib.data_utils import extract_cell_id  # noqa: E402
from pipeline.lib.input_transforms import (  # noqa: E402
    IMG_SIZE,
    INPUT_MODES,
    build_image_transform,
)
from pipeline.lib.spatial_features import (  # noqa: E402
    build_combined_feature_lookup,
    build_spatial_feature_lookup,
)
from pipeline.stagewise.model import create_stagewise_model  # noqa: E402


# Order of the 4 stagewise tasks. Maps L1 prediction index → L2 model.
LINEAGE_ORDER = sorted(cfg.LINEAGES)         # ['Immune', 'Stromal', 'Tumour']
L2_TASK_BY_LINEAGE = {
    "Immune":  "l2_immune",
    "Stromal": "l2_stromal",
    "Tumour":  "l2_tumour",
}

DEFAULT_ROUTING = "soft"
DEFAULT_CALIBRATE = False     # opt-in; calibration takes ~5 min on full val
DEFAULT_TARGET = "hierarchical_accuracy"
DEFAULT_BIAS_MIN = -1.25
DEFAULT_BIAS_MAX = -0.55
DEFAULT_BIAS_STEP = 0.02


# =====================================================================
# Dataset (eval transform only)
# =====================================================================

class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame,
                 spatial_lookup: Optional[Dict[int, np.ndarray]] = None,
                 spatial_dim: int = 0,
                 input_modes: Optional[List[str]] = None):
        self.df = df.reset_index(drop=True)
        self.spatial_lookup = spatial_lookup
        self.spatial_dim = int(spatial_dim) if spatial_lookup is not None else 0
        modes = input_modes or ["full"]
        self.input_modes = list(dict.fromkeys(modes))
        self.transforms = {
            mode: build_image_transform(train=False, input_mode=mode)
            for mode in self.input_modes
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = Path(row["filepath"])
        with Image.open(path) as pil:
            image = pil.convert("RGB")
        images = {mode: transform(image) for mode, transform in self.transforms.items()}
        if self.spatial_lookup is None:
            return images
        cell_id = extract_cell_id(path)
        vec = self.spatial_lookup.get(cell_id) if cell_id is not None else None
        if vec is None:
            spatial = np.zeros(self.spatial_dim, dtype=np.float32)
        else:
            spatial = np.asarray(vec, dtype=np.float32)
        return images, torch.from_numpy(spatial)


# =====================================================================
# Model loading
# =====================================================================

def _infer_backbone_from_state_dict(state_dict: dict) -> str:
    keys = list(state_dict.keys())
    # Phikon (HuggingFace ViT wrapped via _PhikonWrap.hf) — most specific check first.
    if any(k.startswith("backbone.hf.") for k in keys):
        return "phikon"
    if any(k.startswith("backbone.") or k.startswith("projection.") for k in keys):
        return "vit"
    return "resnet"


def _infer_lora_from_state_dict(state_dict: dict) -> Tuple[int, int]:
    """Detect LoRA blocks count and rank from a Phikon ckpt.

    Returns (n_blocks, rank). Both 0 if no LoRA keys present.
    """
    if not isinstance(state_dict, dict):
        return 0, 0
    block_indices = set()
    rank = 0
    for k, v in state_dict.items():
        if k.endswith(".lora_A") and hasattr(v, "ndim") and v.ndim == 2:
            # Phikon LoRA keys: backbone.hf.encoder.layer.<N>.attention.attention.<query|value>.lora_A
            import re as _re
            m = _re.search(r"\.layer\.(\d+)\.", k)
            if m:
                block_indices.add(int(m.group(1)))
                rank = int(v.shape[0])
    return len(block_indices), rank


def _infer_spatial_dim_from_state_dict(state_dict: dict) -> int:
    """Spatial-aware ResNet18 has `spatial_encoder.0.weight` with shape (32, D)."""
    w = state_dict.get("spatial_encoder.0.weight") if isinstance(state_dict, dict) else None
    if w is None or not hasattr(w, "shape") or w.ndim != 2:
        return 0
    return int(w.shape[1])


def _has_aux_imm_str_head(state_dict: dict) -> bool:
    """L1 ckpts trained with --aux-imm-str-weight > 0 have `aux_imm_str.*` keys."""
    return isinstance(state_dict, dict) and "aux_imm_str.weight" in state_dict


def _load_names_from_split(splits_dir: Path, task: str) -> List[str]:
    if task == "l1_lineage":
        csv_name = "label_map_l1.csv"
    elif task == "l2_immune":
        csv_name = "label_map_l2_Immune.csv"
    elif task == "l2_stromal":
        csv_name = "label_map_l2_Stromal.csv"
    elif task == "l2_tumour":
        csv_name = "label_map_l2_Tumour.csv"
    else:
        raise ValueError(f"Cannot infer class names for task {task}")
    df = pd.read_csv(splits_dir / csv_name).sort_values("label")
    name_col = next(c for c in df.columns if c != "label")
    return df[name_col].tolist()


def _fallback_raw_class_names(checkpoint_path: Path, task: str, splits_dir: Path) -> List[str]:
    """Infer class order for raw .pth files without metadata.

    New pipeline checkpoints should use best_checkpoint.pt, which stores
    class_names explicitly.  This fallback exists for Jianhao's older standalone
    best_model.pth files.
    """
    path_text = str(checkpoint_path)
    if task == "l2_immune" and (
        "immune_subhier_restored" in path_text or "stage1_b_t_mac1_mac2" in path_text
    ):
        return ["B_Cells", "T_Cells", "Macrophages_1", "Macrophages_2"]
    if task == "l1_lineage" and "l1_v2" in path_text:
        return ["Immune", "Stromal", "Tumour"]
    return _load_names_from_split(splits_dir, task)


def _load_stagewise_model(checkpoint_path: Path, device: torch.device,
                          task_hint: str, splits_dir: Path):
    """Load wrapped stagewise checkpoint or raw Jianhao ResNet18 state_dict."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "model_state" in payload:
        state_dict = payload["model_state"]
        class_names = payload["class_names"]
        task = payload.get("task", task_hint)
        backbone = payload.get("backbone", _infer_backbone_from_state_dict(state_dict))
        spatial_dim = int(payload.get("spatial_dim", _infer_spatial_dim_from_state_dict(state_dict)))
        input_mode = payload.get("input_mode", "full")
        feature_set = payload.get("feature_set", "spatial" if spatial_dim > 0 else "none")
    else:
        state_dict = payload
        task = task_hint
        class_names = _fallback_raw_class_names(checkpoint_path, task_hint, splits_dir)
        backbone = _infer_backbone_from_state_dict(state_dict)
        spatial_dim = _infer_spatial_dim_from_state_dict(state_dict)
        input_mode = "full"
        feature_set = "spatial" if spatial_dim > 0 else "none"

    has_aux = _has_aux_imm_str_head(state_dict)
    num_classes = len(class_names)
    build_kwargs = {
        "num_classes": num_classes,
        "backbone": backbone,
        "spatial_dim": spatial_dim,
        "with_aux_imm_str": has_aux,
    }
    if backbone == "phikon":
        # Recover LoRA config + foundation source from the payload (preferred)
        # or from state_dict shapes (fallback for hand-saved ckpts).
        lora_blocks_pl = int(payload.get("lora_blocks", 0)) if isinstance(payload, dict) else 0
        lora_rank_pl = int(payload.get("lora_rank", 0)) if isinstance(payload, dict) else 0
        if lora_blocks_pl == 0 or lora_rank_pl == 0:
            lora_blocks_pl, lora_rank_pl = _infer_lora_from_state_dict(state_dict)
        foundation_checkpoint = (payload.get("foundation_checkpoint")
                                 if isinstance(payload, dict) else None) or "owkin/phikon"
        build_kwargs.update({
            "foundation_checkpoint": foundation_checkpoint,
            "lora_blocks": lora_blocks_pl,
            "lora_rank": lora_rank_pl,
            "lora_alpha": float(payload.get("lora_alpha", 16.0))
                           if isinstance(payload, dict) else 16.0,
        })
    model = create_stagewise_model(**build_kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, class_names, task, backbone, spatial_dim, has_aux, input_mode, feature_set


def _load_all_stagewise(model_dir: Path, device: torch.device,
                        splits_dir: Path, args: argparse.Namespace):
    """Load L1 + 3 L2 models from saved_models/stagewise/{task}/best_checkpoint.pt.

    Returns:
      l1_models, l1_class_names        (L1 lineage classes, ordered alphabetically: Immune/Stromal/Tumour)
      l2_models: dict lineage → model
      l2_class_names: dict lineage → list of subtype names
    """
    if args.l1_checkpoints:
        l1_paths = [Path(p) for p in args.l1_checkpoints]
    elif args.l1_checkpoint:
        l1_paths = [Path(args.l1_checkpoint)]
    else:
        l1_paths = [model_dir / "l1_lineage" / "best_checkpoint.pt"]

    l1_models = []
    l1_names_ref = None
    l1_backbones = []
    l1_spatial_dims: List[int] = []
    l1_has_aux_flags: List[bool] = []
    l1_input_modes: List[str] = []
    l1_feature_sets: List[str] = []
    for l1_path in l1_paths:
        if not l1_path.exists():
            raise FileNotFoundError(f"L1 checkpoint not found: {l1_path}")
        (l1_model, l1_names, _, l1_backbone, l1_spatial_dim,
         l1_has_aux, l1_input_mode, l1_feature_set) = _load_stagewise_model(
            l1_path, device, "l1_lineage", splits_dir)
        if args.l1_input_mode:
            l1_input_mode = args.l1_input_mode
        if l1_names != LINEAGE_ORDER:
            print(f"WARNING: L1 class order {l1_names} != expected {LINEAGE_ORDER}",
                  file=sys.stderr)
        if l1_names_ref is None:
            l1_names_ref = l1_names
        elif l1_names != l1_names_ref:
            raise ValueError(
                f"L1 ensemble checkpoints use different class orders: "
                f"{l1_names_ref} vs {l1_names} ({l1_path})"
            )
        l1_models.append(l1_model)
        l1_backbones.append(l1_backbone)
        l1_spatial_dims.append(l1_spatial_dim)
        l1_has_aux_flags.append(l1_has_aux)
        l1_input_modes.append(l1_input_mode)
        l1_feature_sets.append(l1_feature_set)
    l1_names = l1_names_ref or LINEAGE_ORDER

    l2_models, l2_names = {}, {}
    l2_backbones = {}
    l2_spatial_dims: Dict[str, int] = {}
    l2_input_modes: Dict[str, str] = {}
    l2_feature_sets: Dict[str, str] = {}
    overrides = {
        "Immune": args.l2_immune_checkpoint,
        "Stromal": args.l2_stromal_checkpoint,
        "Tumour": args.l2_tumour_checkpoint,
    }
    for lineage in cfg.LINEAGES:
        task = L2_TASK_BY_LINEAGE[lineage]
        ckpt = Path(overrides[lineage]) if overrides.get(lineage) else (
            model_dir / task / "best_checkpoint.pt")
        if not ckpt.exists():
            raise FileNotFoundError(f"L2 checkpoint missing: {ckpt}")
        m, names, _, backbone, sp_dim, _l2_has_aux, input_mode, feature_set = _load_stagewise_model(
            ckpt, device, task, splits_dir)
        if args.l2_input_mode:
            input_mode = args.l2_input_mode
        l2_models[lineage] = m
        l2_names[lineage] = names
        l2_backbones[lineage] = backbone
        l2_spatial_dims[lineage] = sp_dim
        l2_input_modes[lineage] = input_mode
        l2_feature_sets[lineage] = feature_set
    checkpoint_info = {
        "l1": str(l1_paths[0]),
        "l1_checkpoints": [str(p) for p in l1_paths],
        "l1_backbone": l1_backbones[0] if len(set(l1_backbones)) == 1 else l1_backbones,
        "l1_spatial_dim": l1_spatial_dims[0] if len(set(l1_spatial_dims)) == 1 else l1_spatial_dims,
        "l1_input_mode": l1_input_modes[0] if len(set(l1_input_modes)) == 1 else l1_input_modes,
        "l1_feature_set": l1_feature_sets[0] if len(set(l1_feature_sets)) == 1 else l1_feature_sets,
        "l1_has_aux_imm_str": l1_has_aux_flags[0] if len(l1_has_aux_flags) == 1 else l1_has_aux_flags,
        **{lineage: str(Path(overrides[lineage]) if overrides.get(lineage)
                        else model_dir / L2_TASK_BY_LINEAGE[lineage] / "best_checkpoint.pt")
           for lineage in cfg.LINEAGES},
        "l2_backbones": l2_backbones,
        "l2_spatial_dims": l2_spatial_dims,
        "l2_input_modes": l2_input_modes,
        "l2_feature_sets": l2_feature_sets,
    }
    spatial_dims = {f"l1_{i}": d for i, d in enumerate(l1_spatial_dims)}
    spatial_dims.update(l2_spatial_dims)
    l1_can_collect_aux = len(l1_models) == 1 and bool(l1_has_aux_flags[0])
    return (l1_models, l1_names, l2_models, l2_names,
            checkpoint_info, spatial_dims, l1_can_collect_aux,
            l1_spatial_dims, l2_spatial_dims, l1_input_modes, l2_input_modes)


# =====================================================================
# Inference
# =====================================================================

def _run_inference(loader, l1_models, l1_class_names, l2_models, l2_names, device,
                    l1_bias: Optional[np.ndarray] = None,
                    tta: str = "none",
                    collect_l1_aux: bool = False,
                    l1_spatial_dims: Optional[List[int]] = None,
                    l2_spatial_dims: Optional[Dict[str, int]] = None,
                    l1_input_modes: Optional[List[str]] = None,
                    l2_input_modes: Optional[Dict[str, str]] = None):
    """Returns:
      lineage_logits: (n, 3)   — L1 logits PERMUTED to cfg.LINEAGES order
                                 (col i = logit for cfg.LINEAGES[i]). Optionally
                                 with the calibration bias added.
      subtype_logits_per_sample: list of dicts {head_name: np.ndarray(n_classes,)}
                                 keyed by `lineage_<idx>` where idx is the
                                 cfg.LINEAGES index. Each per-head logit array is
                                 PERMUTED to cfg.SUBTYPE_MAP[lineage] order.
      n_total: int

    The model heads are trained on alphabetically-sorted classes
    (split.py uses `sorted(cfg.LINEAGES)` for L1 and
    `sorted(cfg.SUBTYPE_MAP[lin])` for L2); the eval-time targets and
    helper functions expect cfg-order. We reconcile by permuting the
    output columns here, so the rest of the file can assume cfg-order
    everywhere.
    """
    # Permutation index: `l1_perm[i] = position of cfg.LINEAGES[i] in alphabetical order`.
    # After applying, lineage_logits[:, i] = original alphabetical logit for cfg.LINEAGES[i].
    l1_perm = np.array([l1_class_names.index(lin) for lin in cfg.LINEAGES], dtype=np.int64)
    # Per-lineage subtype permutation: alphabetical → cfg.SUBTYPE_MAP[lineage] order.
    l2_perm = {
        lineage: np.array(
            [l2_names[lineage].index(s) for s in cfg.SUBTYPE_MAP[lineage]], dtype=np.int64,
        )
        for lineage in cfg.LINEAGES
    }

    all_l1_logits = []
    all_l1_aux_logits = [] if collect_l1_aux else None
    l1_spatial_dims = l1_spatial_dims or [0] * len(l1_models)
    l2_spatial_dims = l2_spatial_dims or {lineage: 0 for lineage in cfg.LINEAGES}
    l1_input_modes = l1_input_modes or ["full"] * len(l1_models)
    l2_input_modes = l2_input_modes or {lineage: "full" for lineage in cfg.LINEAGES}
    n_total = len(loader.dataset)
    n_l2 = {lineage: len(cfg.SUBTYPE_MAP[lineage]) for lineage in cfg.LINEAGES}
    l2_logits_buf = {lineage: np.zeros((n_total, n_l2[lineage]), dtype=np.float32)
                     for lineage in cfg.LINEAGES}

    sample_offset = 0
    t0 = time.time()
    n_batches = len(loader)

    def _select_spatial(spatial: Optional[torch.Tensor], required_dim: int) -> Optional[torch.Tensor]:
        required_dim = int(required_dim or 0)
        if required_dim <= 0:
            return None
        if spatial is None:
            raise ValueError(f"Model expects spatial_dim={required_dim}, but dataset has no metadata features.")
        if spatial.size(1) < required_dim:
            raise ValueError(
                f"Dataset metadata dim={spatial.size(1)} is smaller than model spatial_dim={required_dim}."
            )
        return spatial[:, :required_dim]

    def _forward_avg(model, x: torch.Tensor, spatial: Optional[torch.Tensor]) -> np.ndarray:
        """Forward with optional hflip TTA. Average logits, not probabilities,
        so the result still composes with the bias / LA additions downstream.
        """
        if spatial is not None:
            logits = model(x, spatial=spatial)
            if tta == "hflip":
                logits = 0.5 * (logits + model(torch.flip(x, dims=[-1]), spatial=spatial))
        else:
            logits = model(x)
            if tta == "hflip":
                logits = 0.5 * (logits + model(torch.flip(x, dims=[-1])))
        return logits.cpu().numpy()

    def _forward_l1_with_aux(x: torch.Tensor, spatial: Optional[torch.Tensor]):
        """Forward L1 (with aux head) with optional TTA. Returns (main, aux)
        as numpy arrays, both averaged over the TTA views."""
        kwargs = {"return_aux": True}
        if spatial is not None:
            kwargs["spatial"] = spatial
        if len(l1_models) != 1:
            raise ValueError("Aux fusion is only supported for a single L1 model.")
        l1_model = l1_models[0]
        m, a = l1_model(x, **kwargs)
        if tta == "hflip":
            m2, a2 = l1_model(torch.flip(x, dims=[-1]), **kwargs)
            m = 0.5 * (m + m2)
            a = 0.5 * (a + a2)
        return m.cpu().numpy(), a.cpu().numpy()

    def _forward_l1_ensemble(images_by_mode: Dict[str, torch.Tensor],
                             spatial: Optional[torch.Tensor]) -> np.ndarray:
        logits_sum = None
        for model, sp_dim, input_mode in zip(l1_models, l1_spatial_dims, l1_input_modes):
            logits = _forward_avg(
                model,
                images_by_mode[input_mode],
                _select_spatial(spatial, sp_dim),
            )
            logits_sum = logits if logits_sum is None else logits_sum + logits
        return logits_sum / max(len(l1_models), 1)

    with torch.no_grad():
        for bidx, batch in enumerate(loader, 1):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                images_by_mode, spatial = batch
                spatial = spatial.to(device)
            else:
                images_by_mode = batch
                spatial = None
            if torch.is_tensor(images_by_mode):
                images_by_mode = {"full": images_by_mode}
            images_by_mode = {mode: image.to(device) for mode, image in images_by_mode.items()}
            B = next(iter(images_by_mode.values())).size(0)
            # L1 — permute alphabetical model output columns to cfg.LINEAGES order.
            if collect_l1_aux:
                l1_logits_alpha, l1_aux_alpha = _forward_l1_with_aux(
                    images_by_mode[l1_input_modes[0]],
                    _select_spatial(spatial, l1_spatial_dims[0]),
                )
                # Aux output is already in alphabetical [Imm, Str] order — same
                # convention as the L1 main head's [Imm, Str, Tum]. No remap needed.
                all_l1_aux_logits.append(l1_aux_alpha)                       # (B, 2)
            else:
                l1_logits_alpha = _forward_l1_ensemble(images_by_mode, spatial)  # (B, 3) alphabetical
            all_l1_logits.append(l1_logits_alpha[:, l1_perm])                # (B, 3) cfg-order
            # All 3 L2s — same permutation per lineage.
            for lineage in cfg.LINEAGES:
                logits_alpha = _forward_avg(
                    l2_models[lineage],
                    images_by_mode[l2_input_modes[lineage]],
                    _select_spatial(spatial, l2_spatial_dims[lineage]),
                )
                l2_logits_buf[lineage][sample_offset:sample_offset + B] = (
                    logits_alpha[:, l2_perm[lineage]])
            sample_offset += B

            if bidx % 25 == 0 or bidx == n_batches:
                print(f"  batch {bidx}/{n_batches}  ({sample_offset} / {n_total} samples)",
                      flush=True)

    lineage_logits = np.concatenate(all_l1_logits, axis=0)   # (n, 3) in cfg.LINEAGES order
    if l1_bias is not None:
        lineage_logits = lineage_logits + l1_bias.reshape(1, -1)

    # Per-sample dict format for pipeline.lib.evaluation.metrics. Key is
    # "lineage_<idx>" where idx is the cfg.LINEAGES index.
    cfg_idx_for_lineage = {lin: i for i, lin in enumerate(cfg.LINEAGES)}
    subtype_logits_per_sample: List[Dict[str, np.ndarray]] = []
    for i in range(n_total):
        row = {}
        for lineage in cfg.LINEAGES:
            row[f"lineage_{cfg_idx_for_lineage[lineage]}"] = l2_logits_buf[lineage][i]
        subtype_logits_per_sample.append(row)

    print(f"Inference complete in {time.time() - t0:.1f}s.", flush=True)
    aux_logits = (np.concatenate(all_l1_aux_logits, axis=0)
                  if collect_l1_aux else None)
    return lineage_logits, subtype_logits_per_sample, n_total, aux_logits


def _apply_aux_imm_str_fusion(lineage_logits: np.ndarray,
                              aux_logits: np.ndarray,
                              threshold: float) -> np.ndarray:
    """Hard fusion: when |P(Imm) - P(Str)| < threshold AND main argmax is in
    {Imm, Str}, override the lineage choice to follow the aux head. Mirrors
    the e2e fusion in pipeline/e2e/run_evaluation.py:_apply_aux_fusion (mode='hard').

    lineage_logits: (n, 3) in cfg.LINEAGES order (Tumour=0, Immune=1, Stromal=2).
    aux_logits: (n, 2) in [Immune, Stromal] order (alphabetical, training default).
    """
    if threshold <= 0.0 or aux_logits is None or len(aux_logits) == 0:
        return lineage_logits
    imm_idx = cfg.LINEAGES.index("Immune")
    str_idx = cfg.LINEAGES.index("Stromal")
    main_probs = np_softmax(lineage_logits)
    main_pred = lineage_logits.argmax(axis=1)
    is_pair = (main_pred == imm_idx) | (main_pred == str_idx)
    margin = np.abs(main_probs[:, imm_idx] - main_probs[:, str_idx])
    uncertain = is_pair & (margin < threshold)
    n_fused = int(uncertain.sum())
    print(f"  Aux Imm-Str fusion: overriding {n_fused}/{len(lineage_logits)} "
          f"uncertain predictions (threshold={threshold}).", flush=True)
    if n_fused == 0:
        return lineage_logits
    aux_pred = aux_logits.argmax(axis=1)   # 0 = Immune, 1 = Stromal
    new_lineage = np.where(aux_pred == 0, imm_idx, str_idx).astype(np.int64)
    fused = lineage_logits.copy()
    for i in np.where(uncertain)[0]:
        fused[i, new_lineage[i]] = fused[i].max() + 5.0
    return fused


# =====================================================================
# Logit Adjustment (Menon et al., ICLR 2021)
# =====================================================================

def _compute_la_biases(splits_dir: Path, tau: float):
    """Compute the per-lineage and per-(lineage, subtype) log-prior biases.

    Returns:
        la_lineage_bias: (3,) — subtract from lineage_logits in cfg.LINEAGES order
        la_subtype_bias: dict lineage → (k,) — subtract from each L2 head logits
                         in cfg.SUBTYPE_MAP[lineage] order

    The decomposition exploits log P(global) = log P(lineage) + log P(sub | lineage),
    which lets us push LA into existing additive bias slots and compose with
    --calibrate's L1 bias for free.
    """
    if tau <= 0.0:
        return None, None

    df = pd.read_csv(splits_dir / "train.csv")
    counts = df["class_name"].value_counts().to_dict()

    # Within-lineage subtype priors (k-dim probability vectors per lineage).
    la_subtype_bias: Dict[str, np.ndarray] = {}
    lineage_counts = np.zeros(len(cfg.LINEAGES), dtype=np.float64)
    for i, lineage in enumerate(cfg.LINEAGES):
        sub_classes = cfg.SUBTYPE_MAP[lineage]
        sub_counts = np.array(
            [max(1, int(counts.get(s, 0))) for s in sub_classes],
            dtype=np.float64,
        )
        lineage_counts[i] = sub_counts.sum()
        sub_probs = sub_counts / sub_counts.sum()
        la_subtype_bias[lineage] = (-tau * np.log(sub_probs)).astype(np.float32)

    # Lineage-level priors.
    lineage_probs = lineage_counts / lineage_counts.sum()
    la_lineage_bias = (-tau * np.log(lineage_probs)).astype(np.float32)

    return la_lineage_bias, la_subtype_bias


def _apply_la_to_subtype_ps(subtype_ps, la_subtype_bias: Dict[str, np.ndarray]):
    """Add per-(lineage, subtype) LA bias to each per-sample subtype logit dict.

    Mutates and returns the list for in-place efficiency on large eval splits.
    """
    if la_subtype_bias is None:
        return subtype_ps
    head_to_lineage = {f"lineage_{i}": cfg.LINEAGES[i] for i in range(len(cfg.LINEAGES))}
    for row in subtype_ps:
        for head, logits in row.items():
            row[head] = logits + la_subtype_bias[head_to_lineage[head]]
    return subtype_ps


# =====================================================================
# L1 calibration (Jianhao's bias search)
# =====================================================================

def _calibrate_l1_bias(val_lineage_logits: np.ndarray, val_subtype_logits_ps,
                       val_lineage_targets: np.ndarray, val_subtype_targets: np.ndarray,
                       target_metric: str, routing: str,
                       bias_min: float, bias_max: float, bias_step: float,
                       full_grid: bool = False):
    """Grid search over additive L1 logits bias to maximise `target_metric` on val.

    L1 logits get the bias added BEFORE argmax; this corrects systematic L1
    over- or under-confidence on a particular lineage. We search jointly
    over per-lineage bias values (3-D grid of size ((range/step)+1)^3).

    target_metric ∈ {hierarchical_accuracy, lineage_macro_f1,
                     subtype_macro_f1, subtype_weighted_f1}.

    Returns: best_bias (3,) numpy array.
    """
    candidates = np.arange(bias_min, bias_max + bias_step * 0.5, bias_step)
    best_bias = np.zeros(3, dtype=np.float32)
    best_score = -np.inf
    rows = []

    immune_idx = cfg.LINEAGES.index("Immune")
    stromal_idx = cfg.LINEAGES.index("Stromal")
    tumour_idx = cfg.LINEAGES.index("Tumour")
    total = len(candidates) ** (3 if full_grid else 2)
    print(f"  Calibration grid: {total} combos (routing={routing}, target={target_metric})...",
          flush=True)

    if full_grid:
        bias_iter = (
            np.array([bt, bi, bs], dtype=np.float32)
            for bt in candidates for bi in candidates for bs in candidates
        )
    else:
        def _iter_biases():
            for bi in candidates:
                for bs in candidates:
                    bias = np.zeros(3, dtype=np.float32)
                    bias[tumour_idx] = 0.0
                    bias[immune_idx] = bi
                    bias[stromal_idx] = bs
                    yield bias
        bias_iter = _iter_biases()

    for idx, bias in enumerate(bias_iter, 1):
        shifted = val_lineage_logits + bias
        shifted_preds = shifted.argmax(axis=1)

        lineage_metrics = compute_lineage_metrics(shifted, val_lineage_targets)
        subtype_metrics = compute_subtype_metrics(
            val_subtype_logits_ps,
            shifted,
            val_lineage_targets,
            val_subtype_targets,
            routing=routing,
        )
        hierarchical = hierarchical_accuracy_result(
            shifted,
            val_lineage_targets,
            val_subtype_logits_ps,
            val_subtype_targets,
            routing=routing,
        )
        if target_metric == "lineage_macro_f1":
            score = lineage_metrics["macro_f1"]
        elif target_metric == "subtype_macro_f1":
            score = subtype_metrics["macro_f1"]
        elif target_metric == "subtype_weighted_f1":
            offsets = [0]
            for lin in cfg.LINEAGES:
                offsets.append(offsets[-1] + len(cfg.SUBTYPE_MAP[lin]))
            global_targets = np.array([
                offsets[int(val_lineage_targets[i])] + int(val_subtype_targets[i])
                for i in range(len(val_lineage_targets))
            ])
            score = f1_score(
                global_targets,
                subtype_metrics["predictions"],
                labels=list(range(offsets[-1])),
                average="weighted",
                zero_division=0,
            )
        else:
            score = hierarchical["hierarchical_accuracy"]

        row = {
            "b_tumour": float(bias[tumour_idx]),
            "b_immune": float(bias[immune_idx]),
            "b_stromal": float(bias[stromal_idx]),
            "score": float(score),
            "hierarchical_accuracy": hierarchical["hierarchical_accuracy"],
            "lineage_macro_f1": lineage_metrics["macro_f1"],
            "subtype_macro_f1": subtype_metrics["macro_f1"],
        }
        rows.append(row)
        if score > best_score:
            best_score = score
            best_bias = bias.copy()

        if idx % 200 == 0 or idx == total:
            print(f"    swept {idx}/{total}, current best score "
                  f"= {best_score:.4f} at bias {best_bias.tolist()}", flush=True)

    print(f"  Best bias on val: {best_bias.tolist()}  (score={best_score:.4f})",
          flush=True)
    return best_bias, pd.DataFrame(rows)


# =====================================================================
# Plots
# =====================================================================

def _plot_per_lineage_subtype_breakdown(lineage_targets, lineage_preds,
                                         subtype_f1_per_class, subtype_recall_per_class,
                                         output_dir: Path):
    """Same layout as pipeline/e2e/run_evaluation.py's plot."""
    n_lineages = len(cfg.LINEAGES)
    lin_f1 = f1_score(lineage_targets, lineage_preds,
                      labels=list(range(n_lineages)), average=None, zero_division=0)
    lin_acc = recall_score(lineage_targets, lineage_preds,
                            labels=list(range(n_lineages)), average=None, zero_division=0)

    offsets, running = [], 0
    for lin in cfg.LINEAGES:
        offsets.append(running)
        running += len(cfg.SUBTYPE_MAP[lin])

    bar_w, col_f1, col_acc = 0.35, "#2196F3", "#66BB6A"

    saved = []
    for lin_idx, lin_name in enumerate(cfg.LINEAGES):
        subtypes = cfg.SUBTYPE_MAP[lin_name]
        off = offsets[lin_idx]
        labels = ["Lineage"] + [s.replace("_", "\n") for s in subtypes]
        x = np.arange(len(labels), dtype=float)

        f1_vals = [lin_f1[lin_idx]] + [subtype_f1_per_class[off + i] for i in range(len(subtypes))]
        acc_vals = [lin_acc[lin_idx]] + [subtype_recall_per_class[off + i] for i in range(len(subtypes))]

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))
        b1 = ax.bar(x - bar_w / 2, f1_vals, bar_w, label="F1", color=col_f1, alpha=0.85)
        b2 = ax.bar(x + bar_w / 2, acc_vals, bar_w, label="Accuracy (Recall)",
                    color=col_acc, alpha=0.85)
        for bar in (b1[0], b2[0]):
            bar.set_edgecolor("#333333")
            bar.set_linewidth(2.0)
        for bar, val in list(zip(b1, f1_vals)) + list(zip(b2, acc_vals)):
            if val >= 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        ax.axvline(x=0.75, color="gray", linestyle="--", alpha=0.5, linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 1.25)
        ax.set_ylabel("Score")
        ax.set_title(
            f"{lin_name}   |   Lineage F1: {lin_f1[lin_idx]:.3f}   "
            f"Lineage Accuracy: {lin_acc[lin_idx]:.3f}",
            fontsize=11, fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        fname = output_dir / f"lineage_subtype_breakdown_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname.name)
    return saved


def _plot_metrics_summary(metrics: dict, output_path: Path, title_suffix: str = ""):
    colours = ["#2196F3"] * 3 + ["#FF9800"] + ["#4CAF50"] * 3 + ["#E53935"]
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                  color=colours[: len(metrics)], alpha=0.85, width=0.6, edgecolor="white")
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(f"Stagewise Evaluation Metrics Summary{title_suffix}")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Main
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stagewise Step 3: chained L1 → L2 evaluation (mirrors pipeline/e2e/run_evaluation.py output).")
    p.add_argument("--model-dir", type=str, default="saved_models/stagewise",
                   help="Directory containing l1_lineage/, l2_immune/, l2_stromal/, l2_tumour/")
    p.add_argument("--splits-dir", type=str, default="pipeline/stagewise/splits",
                   help="Directory with train.csv / val.csv / test.csv")
    p.add_argument("--save-dir", type=str, default="results/stagewise/test_calibrated",
                   help="Where to write evaluation_summary.txt + plots.")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--routing", choices=["hard", "soft"], default=DEFAULT_ROUTING,
                   help="hard: L1 argmax routes to one L2. soft: P(lineage)*P(subtype|lineage).")
    p.add_argument("--l1-checkpoint", type=str, default=None,
                   help="Optional L1 checkpoint override. Supports wrapped best_checkpoint.pt or raw .pth.")
    p.add_argument("--l1-checkpoints", nargs="+", default=None,
                   help="Optional list of L1 checkpoints. Their logits are averaged as an ensemble. "
                        "When set, this takes precedence over --l1-checkpoint.")
    p.add_argument("--l2-immune-checkpoint", type=str, default=None)
    p.add_argument("--l2-stromal-checkpoint", type=str, default=None)
    p.add_argument("--l2-tumour-checkpoint", "--l2-tumor-checkpoint",
                   dest="l2_tumour_checkpoint", type=str, default=None)
    p.add_argument("--l1-input-mode", choices=list(INPUT_MODES), default=None,
                   help="Override L1 image view. By default this is read from each "
                        "checkpoint metadata, falling back to 'full' for old ckpts.")
    p.add_argument("--l2-input-mode", choices=list(INPUT_MODES), default=None,
                   help="Override all L2 image views. Default: checkpoint metadata / full.")
    p.add_argument("--calibrate", dest="calibrate", action="store_true",
                   default=DEFAULT_CALIBRATE,
                   help="Search additive L1 bias on val before scoring. "
                        "Off by default (~5 min cost on full val). Pass to enable.")
    p.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                   help="Explicitly disable L1 bias calibration (for back-compat).")
    p.add_argument("--target", choices=["hierarchical_accuracy", "lineage_macro_f1",
                                         "subtype_macro_f1", "subtype_weighted_f1"],
                   default=DEFAULT_TARGET,
                   help="Validation metric used when --calibrate is enabled.")
    p.add_argument("--bias-min", type=float, default=DEFAULT_BIAS_MIN)
    p.add_argument("--bias-max", type=float, default=DEFAULT_BIAS_MAX)
    p.add_argument("--bias-step", type=float, default=DEFAULT_BIAS_STEP)
    p.add_argument("--full-bias-grid", action="store_true",
                   help="Search all three lineage biases. Default keeps Tumour bias at 0 and searches Immune/Stromal only.")
    p.add_argument("--tta", choices=["none", "hflip"], default="none",
                   help="Test-time augmentation. 'hflip' = average logits over (x, flip(x)). "
                        "Universal cheap +0.3-1pp on most architectures. 2× inference cost.")
    p.add_argument("--la-tau", type=float, default=0.0,
                   help="Logit Adjustment strength: subtract τ * log(prior) from final 13-class "
                        "log-probabilities. 0 disables. Try 0.05-0.25 to trade accuracy for "
                        "minority recall (per Menon et al., ICLR 2021). Composes additively "
                        "with --calibrate bias in logit space.")
    p.add_argument("--cbr-path", type=str, default="Data/metadata_code/cbr.csv",
                   help="Path to cbr.csv (used only when checkpoints have spatial_dim > 0).")
    p.add_argument("--aux-fusion-threshold", type=float, default=0.0,
                   help="Hard fusion threshold for the L1 aux Imm-vs-Str head. "
                        "0 disables (default). When |P(Imm) - P(Str)| < threshold "
                        "and the main argmax is Imm/Str, override the lineage choice "
                        "to follow the aux head. Try 0.10-0.20; >0.25 hurts Endothelial.")
    p.add_argument("--predictions-out", type=str, default=None,
                   help="If set, also dump per-cell (path, gt_flat, pred_flat) to this "
                        ".npz file. Used by scripts/agreement_from_npz.py for "
                        "cross-model agreement analysis.")
    return p.parse_args()


def _load_eval_df(splits_dir: Path, split: str) -> pd.DataFrame:
    return pd.read_csv(splits_dir / f"{split}.csv")


def _df_targets(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lineage_target, subtype_target_local) arrays aligned to df rows."""
    lineage_to_idx = {lin: i for i, lin in enumerate(cfg.LINEAGES)}
    sub_local = {lin: {s: i for i, s in enumerate(cfg.SUBTYPE_MAP[lin])}
                 for lin in cfg.LINEAGES}

    lineage_t = np.array([lineage_to_idx[l] for l in df["lineage"]], dtype=np.int64)
    subtype_t = np.array([sub_local[df.iloc[i]["lineage"]][df.iloc[i]["class_name"]]
                          for i in range(len(df))], dtype=np.int64)
    return lineage_t, subtype_t


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load all 4 stagewise models
    print(f"\nLoading stagewise models from {args.model_dir}...")
    splits_dir = Path(args.splits_dir)
    (l1_models, l1_class_names, l2_models, l2_class_names,
     checkpoint_info, spatial_dims, l1_has_aux,
     l1_spatial_dims, l2_spatial_dims, l1_input_modes, l2_input_modes) = _load_all_stagewise(
        Path(args.model_dir), device, splits_dir, args)
    if l1_has_aux:
        print(f"  L1 has aux Imm-vs-Str head. Fusion threshold = "
              f"{args.aux_fusion_threshold} ({'enabled' if args.aux_fusion_threshold > 0 else 'disabled'}).",
              flush=True)
    elif args.aux_fusion_threshold > 0:
        print(f"  WARNING: --aux-fusion-threshold {args.aux_fusion_threshold} "
              f"requested but L1 ckpt has no aux head; fusion disabled.", flush=True)
    print(f"  L1 classes: {l1_class_names}")
    if len(l1_models) > 1:
        print(f"  L1 ensemble: {len(l1_models)} checkpoints", flush=True)
    for lin, names in l2_class_names.items():
        print(f"  L2 [{lin}] classes: {names}")
    print(f"  Checkpoints: {checkpoint_info}")

    input_modes = list(dict.fromkeys(list(l1_input_modes) + list(l2_input_modes.values())))
    print(f"  Input modes: L1={l1_input_modes}, L2={l2_input_modes}", flush=True)

    # If any head has spatial_dim > 0, build the metadata feature lookup once.
    needs_spatial = any(d > 0 for d in spatial_dims.values())
    spatial_lookup: Optional[Dict[int, np.ndarray]] = None
    spatial_dim_for_dataset = 0
    if needs_spatial:
        spatial_dim_for_dataset = max(int(d) for d in spatial_dims.values() if d > 0)
        print(f"  Spatial features: enabled (dim={spatial_dim_for_dataset}). "
              f"Loading lookup from {args.cbr_path}...", flush=True)
        if spatial_dim_for_dataset > 5:
            spatial_lookup = build_combined_feature_lookup(Path(args.cbr_path))
        else:
            spatial_lookup = build_spatial_feature_lookup(Path(args.cbr_path))
        print(f"  Spatial lookup ready: {len(spatial_lookup)} cells.", flush=True)

    # ---- LA priors (computed once from train.csv) ----
    la_lineage_bias, la_subtype_bias = _compute_la_biases(splits_dir, args.la_tau)
    if args.la_tau > 0:
        print(f"\nLogit Adjustment τ={args.la_tau}", flush=True)
        print(f"  lineage bias: {la_lineage_bias.tolist()}", flush=True)
        for lin, b in la_subtype_bias.items():
            print(f"  {lin} subtype bias: {b.tolist()}", flush=True)

    # ---- Calibration on val (optional) ----
    # Calibration searches L1 bias WITHOUT LA active so it captures the
    # model's own miscalibration. LA is applied uniformly post-hoc; the two
    # biases compose additively in logit space.
    l1_bias = None
    if args.calibrate:
        print("\n=== L1 calibration ===", flush=True)
        df_val = _load_eval_df(splits_dir, "val")
        val_loader = DataLoader(
            EvalDataset(df_val, spatial_lookup=spatial_lookup,
                        spatial_dim=spatial_dim_for_dataset,
                        input_modes=input_modes),
            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        )
        val_lineage_t, val_subtype_t = _df_targets(df_val)
        val_lineage_logits, val_subtype_ps, _, val_aux = _run_inference(
            val_loader, l1_models, l1_class_names, l2_models, l2_class_names,
            device, l1_bias=None, tta=args.tta,
            collect_l1_aux=(l1_has_aux and args.aux_fusion_threshold > 0),
            l1_spatial_dims=l1_spatial_dims,
            l2_spatial_dims=l2_spatial_dims,
            l1_input_modes=l1_input_modes,
            l2_input_modes=l2_input_modes)
        if val_aux is not None and args.aux_fusion_threshold > 0:
            val_lineage_logits = _apply_aux_imm_str_fusion(
                val_lineage_logits, val_aux, args.aux_fusion_threshold)
        l1_bias, bias_search_df = _calibrate_l1_bias(
            val_lineage_logits, val_subtype_ps, val_lineage_t, val_subtype_t,
            target_metric=args.target,
            routing=args.routing,
            bias_min=args.bias_min,
            bias_max=args.bias_max,
            bias_step=args.bias_step,
            full_grid=args.full_bias_grid,
        )
        bias_search_df.to_csv(save_dir / "val_bias_search.csv", index=False)

    # ---- Run on the requested split ----
    df_eval = _load_eval_df(splits_dir, args.split)
    eval_loader = DataLoader(
        EvalDataset(df_eval, spatial_lookup=spatial_lookup,
                    spatial_dim=spatial_dim_for_dataset,
                    input_modes=input_modes),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    print(f"\n=== Evaluation on {args.split} split (n={len(df_eval)}) ===", flush=True)

    lineage_targets, subtype_targets = _df_targets(df_eval)
    lineage_logits, subtype_logits_ps, _, eval_aux = _run_inference(
        eval_loader, l1_models, l1_class_names, l2_models, l2_class_names,
        device, l1_bias=l1_bias, tta=args.tta,
        collect_l1_aux=(l1_has_aux and args.aux_fusion_threshold > 0),
        l1_spatial_dims=l1_spatial_dims,
        l2_spatial_dims=l2_spatial_dims,
        l1_input_modes=l1_input_modes,
        l2_input_modes=l2_input_modes)
    if eval_aux is not None and args.aux_fusion_threshold > 0:
        lineage_logits = _apply_aux_imm_str_fusion(
            lineage_logits, eval_aux, args.aux_fusion_threshold)

    # ---- Apply Logit Adjustment after inference (composes with l1_bias above) ----
    if args.la_tau > 0:
        lineage_logits = lineage_logits + la_lineage_bias.reshape(1, -1)
        subtype_logits_ps = _apply_la_to_subtype_ps(subtype_logits_ps, la_subtype_bias)

    # ---- Metrics (reusing pipeline.lib.evaluation helpers — same as pipeline/e2e) ----
    lineage_metrics = compute_lineage_metrics(lineage_logits, lineage_targets)
    subtype_metrics = compute_subtype_metrics(subtype_logits_ps, lineage_logits,
                                              lineage_targets, subtype_targets,
                                              routing=args.routing)

    # ---- Optional per-cell prediction dump (for cross-model agreement) ----
    if args.predictions_out:
        offsets, _total = [], 0
        for lin in cfg.LINEAGES:
            offsets.append(_total)
            _total += len(cfg.SUBTYPE_MAP[lin])
        gt_flat = np.array(
            [offsets[int(lineage_targets[i])] + int(subtype_targets[i])
             for i in range(len(lineage_targets))], dtype=np.int64,
        )
        pred_flat = np.asarray(subtype_metrics["predictions"], dtype=np.int64)
        paths = np.array(df_eval["filepath"].tolist(), dtype=object)
        out_path = Path(args.predictions_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, paths=paths, gt=gt_flat, preds=pred_flat)
        print(f"Saved per-cell predictions → {out_path}")
    hierarchical = hierarchical_accuracy_result(lineage_logits, lineage_targets,
                                                 subtype_logits_ps, subtype_targets,
                                                 routing=args.routing)
    ece = expected_calibration_error(lineage_logits, lineage_targets)

    # ---- Print / save text summary (same field layout as e2e) ----
    print("\nResults:")
    print(f"  Lineage macro F1       : {lineage_metrics['macro_f1']:.4f}")
    print(f"  Lineage balanced acc   : {lineage_metrics['balanced_accuracy']:.4f}")
    print(f"  Lineage top-2 acc      : {top_k_accuracy(lineage_logits, lineage_targets, k=2):.4f}")
    print(f"  Subtype macro F1       : {subtype_metrics['macro_f1']:.4f}")
    print(f"  Hierarchical accuracy  : {hierarchical['hierarchical_accuracy']:.4f}")
    print(f"  Lineage acc            : {hierarchical['lineage_acc']:.4f}")
    print(f"  Subtype acc            : {hierarchical['subtype_acc']:.4f}")
    print(f"  ECE                    : {ece:.4f}")

    # ---- Plots (mirror pipeline/e2e/run_evaluation.py) ----
    fig = plot_confusion_matrix(lineage_targets, lineage_metrics["predictions"],
                                 cfg.LINEAGES, title="Lineage confusion matrix (stagewise)")
    fig.savefig(save_dir / "confusion_lineage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_dir / 'confusion_lineage.png'}")

    # Per-lineage subtype confusion
    for lin_idx, lin_name in enumerate(cfg.LINEAGES):
        sub_classes = cfg.SUBTYPE_MAP[lin_name]
        n_sub = len(sub_classes)
        mask = lineage_targets == lin_idx
        if mask.sum() == 0:
            continue
        tgt_local = subtype_targets[mask]
        prd_local = []
        for i in np.where(mask)[0]:
            head = f"lineage_{lin_idx}"
            prd_local.append(int(np.argmax(subtype_logits_ps[i][head])))
        prd_local = np.array(prd_local)
        cm = sk_confusion_matrix(tgt_local, prd_local, labels=list(range(n_sub)))
        fig, ax = plt.subplots(figsize=(max(5, n_sub * 1.4), max(4, n_sub * 1.2)))
        im = ax.imshow(cm, cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(n_sub), yticks=np.arange(n_sub),
               xticklabels=sub_classes, yticklabels=sub_classes,
               ylabel="True", xlabel="Predicted",
               title=f"{lin_name} subtype confusion (stagewise)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=9)
        plt.tight_layout()
        fname = save_dir / f"confusion_subtype_{lin_name.lower()}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname.name}")

    fig = plot_reliability_diagram(lineage_logits, lineage_targets)
    fig.savefig(save_dir / "reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reliability_diagram.png")

    metrics_summary = {
        "Lineage\nMacro F1": lineage_metrics["macro_f1"],
        "Lineage\nBalanced Acc": lineage_metrics["balanced_accuracy"],
        "Lineage\nTop-2 Acc": lineage_metrics["top2_accuracy"],
        "Subtype\nMacro F1": subtype_metrics["macro_f1"],
        "Hierarchical\nAccuracy": hierarchical["hierarchical_accuracy"],
        "Lineage\nAcc": hierarchical["lineage_acc"],
        "Subtype\nAcc": hierarchical["subtype_acc"],
        "ECE": ece,
    }
    suffix = " (calibrated)" if args.calibrate else ""
    _plot_metrics_summary(metrics_summary, save_dir / "metrics_summary.png", suffix)
    print("Saved metrics_summary.png")

    # Per-lineage subtype F1+Accuracy bars
    saved = _plot_per_lineage_subtype_breakdown(
        lineage_targets, lineage_metrics["predictions"],
        subtype_metrics["f1_per_class"], subtype_metrics["recall_per_class"], save_dir)
    for s in saved:
        print(f"Saved {s}")

    # Subtype per-class bar chart
    n_cls = len(subtype_metrics["f1_per_class"])
    all_subtypes_flat = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
    cls_names = all_subtypes_flat[:n_cls]
    x = np.arange(n_cls)
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(9, n_cls * 1.4), 5))
    ax.bar(x - w, subtype_metrics["precision_per_class"], w, label="Precision",
           color="#42A5F5", alpha=0.85)
    ax.bar(x, subtype_metrics["recall_per_class"], w, label="Recall",
           color="#66BB6A", alpha=0.85)
    ax.bar(x + w, subtype_metrics["f1_per_class"], w, label="F1",
           color="#FFA726", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(cls_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title("Stagewise — Subtype Per-Class Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, sup in enumerate(subtype_metrics["support_per_class"]):
        ax.text(i, -0.08, f"n={sup}", ha="center", va="top", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform())
    plt.tight_layout()
    fig.savefig(save_dir / "subtype_per_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved subtype_per_class.png")

    # ---- Lineage-level breakdown (Mac2 → Stromal etc.) ----
    breakdown_lines = ["", "Lineage-level recall per subtype:"]
    for lin_idx, lin_name in enumerate(cfg.LINEAGES):
        sub_classes = cfg.SUBTYPE_MAP[lin_name]
        for sub_idx, sub_name in enumerate(sub_classes):
            mask = (lineage_targets == lin_idx) & (subtype_targets == sub_idx)
            n = int(mask.sum())
            if n == 0:
                continue
            preds_for_these = lineage_metrics["predictions"][mask]
            dist = [float((preds_for_these == k).sum()) / n for k in range(len(cfg.LINEAGES))]
            dist_str = ", ".join(f"{cfg.LINEAGES[k]}={dist[k]:.2f}"
                                  for k in range(len(cfg.LINEAGES)))
            line = (f"  {lin_name}/{sub_name:<25s} (n={n:>5d}) -> "
                    f"recall={dist[lin_idx]:.3f}  [{dist_str}]")
            print(line)
            breakdown_lines.append(line)

    # ---- Save evaluation_summary.txt (same field layout as pipeline/e2e) ----
    summary_path = save_dir / "evaluation_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write(f"Stagewise evaluation ({args.split} split)\n")
        fp.write(f"model_dir: {args.model_dir}\n")
        fp.write(f"routing: {args.routing}\n")
        fp.write(f"checkpoints: {checkpoint_info}\n")
        fp.write(f"calibrated: {args.calibrate}")
        if args.calibrate and l1_bias is not None:
            fp.write(f"  bias={l1_bias.tolist()}  target={args.target}")
        fp.write("\n")
        fp.write(f"tta: {args.tta}\n")
        fp.write(f"la_tau: {args.la_tau}")
        if args.la_tau > 0 and la_lineage_bias is not None:
            fp.write(f"  lineage_bias={la_lineage_bias.tolist()}")
        fp.write("\n")
        fp.write(f"l1_has_aux_imm_str: {l1_has_aux}\n")
        fp.write(f"aux_fusion_threshold: {args.aux_fusion_threshold}\n\n")

        fp.write("Lineage metrics:\n")
        for k, v in lineage_metrics.items():
            if k not in ("confusion_matrix", "predictions"):
                fp.write(f"{k}: {v}\n")
        fp.write("\nSubtype metrics:\n")
        for k, v in subtype_metrics.items():
            fp.write(f"{k}: {v}\n")
        fp.write("\nHierarchical metrics:\n")
        for k, v in hierarchical.items():
            fp.write(f"{k}: {v}\n")
        fp.write(f"\nECE: {ece}\n")
        for line in breakdown_lines:
            fp.write(line + "\n")
    print(f"\nSaved {summary_path}")
    print(f"\nDone — all files in {save_dir}")


if __name__ == "__main__":
    main()
