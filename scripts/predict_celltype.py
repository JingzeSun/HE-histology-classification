"""Cell-type prediction wrapper.

Loads a saved checkpoint and runs single-image inference. Supports every
deployment-candidate model in this repo:

  * flat 13/14-class (flat/models/{vit_flat,resnet_flat})
  * e2e hierarchical (pipeline/e2e/models/{vit_hierarchy,resnet_hierarchy,mobilenet_hierarchy})
  * stagewise hierarchical (pipeline/stagewise/model.py — 4 checkpoints chained L1 → L2)
  * with or without spatial neighbour features (5-dim) / shape features (7-dim) / both (12-dim)

Auto-detects from the checkpoint's state_dict / metadata:
  - architecture (flat vs e2e hierarchical vs stagewise)
  - backbone (vit / resnet / mobilenet)
  - whether spatial / shape features were used during training and what dim

For stagewise, point --weights either at a single task checkpoint (e.g.
saved_models/stagewise/l1_lineage/best_checkpoint.pt — siblings are auto-
discovered from the parent directory) or directly at the parent directory
(saved_models/stagewise/) that contains l1_lineage/, l2_immune/,
l2_stromal/, l2_tumour/.

Usage as a library (recommended for the APP):

    from scripts.predict_celltype import CellTypePredictor

    pred = CellTypePredictor("saved_models/e2e/vit_b128_v3_defer/best_checkpoint.pt")
    print(pred.summary())                       # what got loaded, what extra inputs are needed

    out = pred.predict("path/to/cell.png")
    # out["predicted_class"], out["confidence"], out["all_probs"], ...

If the model was trained with spatial features, supply them at predict-time:

    out = pred.predict("cell.png", spatial=[0.3, 1.5, 0.7, 0.2, 0.8])

Or auto-compute them from a cbr.csv neighbour table (slow on first call,
cached after that):

    out = pred.predict("cell.png", cell_id=12345, cbr_path="Data/metadata_code/cbr.csv")

CLI:

    python scripts/predict_celltype.py \
        --weights saved_models/e2e/vit_b128_v3_defer/best_checkpoint.pt \
        --image path/to/cell.png

    # or with manual spatial vector
    python scripts/predict_celltype.py --weights ... --image cell.png \
        --spatial 0.3 1.5 0.7 0.2 0.8

    # or with auto-computed spatial from cbr.csv
    python scripts/predict_celltype.py --weights ... --image cell.png \
        --cell-id 12345 --cbr-path Data/metadata_code/cbr.csv
"""
import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

# Make `pipeline` and `flat` importable regardless of how this script is invoked.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.spatial_features import (  # noqa: E402
    SPATIAL_FEATURE_DIM,
    SHAPE_FEATURE_DIM,
    build_spatial_feature_lookup,
    zero_features,
    zero_shape_features,
)


# Ordered subtype list (per lineage) — the e2e subtype head index space.
ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]

# Stagewise: 4 chained heads. L1 picks the lineage, then the matching L2 head
# picks the subtype within that lineage.
STAGEWISE_TASKS = ("l1_lineage", "l2_tumour", "l2_immune", "l2_stromal")
STAGEWISE_L2_BY_LINEAGE = {
    "Tumour": "l2_tumour",
    "Immune": "l2_immune",
    "Stromal": "l2_stromal",
}


@dataclass
class ModelInfo:
    architecture: str        # "flat" | "e2e_hierarchical" | "stagewise"
    backbone: str            # "vit" | "resnet" | "mobilenet"
    head: str                # "linear" | "mlp"
    use_spatial: bool        # neighbour features (5-dim)
    use_shape: bool          # morphology features (7-dim)
    spatial_dim: int         # total spatial-encoder input dim (0 / 5 / 7 / 12)
    num_classes: int         # 13 / 14 (flat) or sum(subtype_counts) (e2e/stagewise)
    class_names: list = field(default_factory=list)


# ----------------------- checkpoint introspection -----------------------

def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for k in ("model_state", "state_dict", "model"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k]
    return payload


def _detect_backbone(state_dict) -> str:
    keys = list(state_dict.keys())
    if any(k.startswith("backbone.class_token") or k.startswith("backbone.encoder.") for k in keys):
        return "vit"
    if any(k.startswith("backbone.features.") for k in keys):
        return "mobilenet"
    return "resnet"


def _detect_architecture(state_dict) -> str:
    """Distinguish flat (single classifier) from e2e (lineage_head + subtype_heads)."""
    if any(k.startswith("subtype_heads.") or k.startswith("lineage_head.") for k in state_dict):
        return "e2e_hierarchical"
    return "flat"


def _detect_head(state_dict, architecture: str) -> str:
    if architecture == "e2e_hierarchical":
        for k in state_dict:
            if re.match(r"^subtype_heads\.lineage_\d+\.0\.weight$", k):
                return "mlp"
        return "linear"
    # flat: classifier.weight (linear) vs classifier.0.weight (mlp Sequential)
    for k in state_dict:
        if re.match(r"^classifier\.0\.weight$", k):
            return "mlp"
    return "linear"


def _detect_spatial_dim(state_dict) -> int:
    """Read the spatial_encoder's first Linear input dim. 0 if no encoder."""
    for k, v in state_dict.items():
        if k.startswith("spatial_encoder.") and k.endswith(".weight") and v.ndim == 2:
            return int(v.shape[1])
    return 0


def _spatial_dim_to_flags(spatial_dim: int) -> tuple[bool, bool]:
    """Reverse-engineer use_spatial / use_shape from the encoder's input dim."""
    if spatial_dim == SPATIAL_FEATURE_DIM:
        return True, False
    if spatial_dim == SHAPE_FEATURE_DIM:
        return False, True
    if spatial_dim == SPATIAL_FEATURE_DIM + SHAPE_FEATURE_DIM:
        return True, True
    return False, False


def _detect_num_classes(state_dict, architecture: str) -> int:
    if architecture == "flat":
        # find the final linear layer's output dim
        for k in ("classifier.weight", "classifier.6.weight", "classifier.4.weight"):
            if k in state_dict:
                return int(state_dict[k].shape[0])
        # Fallback: scan
        for k, v in state_dict.items():
            if k.startswith("classifier.") and k.endswith(".weight") and v.ndim == 2:
                return int(v.shape[0])
        raise RuntimeError("Could not detect flat num_classes from state_dict.")
    # e2e: sum of all subtype_heads' output dims
    total = 0
    for k, v in state_dict.items():
        if re.match(r"^subtype_heads\.lineage_\d+(\.weight$|\.\d+\.weight$)", k):
            # Only the FINAL Linear of each head — the one whose output is the class count.
            # For linear head: subtype_heads.lineage_X.weight (single Linear).
            # For mlp head: subtype_heads.lineage_X.6.weight (last Linear after activations).
            if k.endswith("subtype_heads.lineage_" + k.split("lineage_")[1].split(".")[0] + ".weight") \
               or re.match(r"^subtype_heads\.lineage_\d+\.\d+\.weight$", k):
                # only count if it's the LAST Linear of that head — heuristic: class counts are 4/4/5
                if v.ndim == 2 and 2 <= v.shape[0] <= 10:
                    total += int(v.shape[0])
    if total == 0:
        # Fallback: count via SUBTYPE_MAP
        return sum(len(cfg.SUBTYPE_MAP[lin]) for lin in cfg.LINEAGES)
    return total


# ------------------------------- model factories ------------------------

def _build_flat_model(backbone: str, num_classes: int, mlp_head: bool):
    if backbone == "vit":
        from pipeline.flat.models.vit_flat import FlatViT
        return FlatViT(num_classes=num_classes, mlp_head=mlp_head)
    if backbone == "resnet":
        from pipeline.flat.models.resnet_flat import FlatResNet18
        return FlatResNet18(num_classes=num_classes, mlp_head=mlp_head)
    raise ValueError(f"Unsupported flat backbone: {backbone}")


def _build_e2e_model(backbone: str, mlp_head: bool, spatial_dim: int):
    from pipeline.e2e.models import create_model
    subtype_counts = [len(cfg.SUBTYPE_MAP[lin]) for lin in cfg.LINEAGES]
    return create_model(
        backbone,
        num_lineages=len(cfg.LINEAGES),
        subtype_counts=subtype_counts,
        mlp_head=mlp_head,
        spatial_dim=spatial_dim,
    )


# -------------------------------- transforms ----------------------------

def _build_eval_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------- CellTypePredictor ---------------------------

class CellTypePredictor:
    """Load a checkpoint once, predict many times.

    Auto-detects everything from the .pt file. The only thing the caller
    must supply at predict-time is the spatial vector (or the cell_id +
    cbr_path) IF the model was trained with spatial / shape features.

    Cascade refinement (optional): pass `fix_dir=` pointing at a directory
    such as saved_models/fix/. Any best_checkpoint.pt under
    fix_dir/<fix_name>_<backbone>/ is loaded as a sub-classifier; when the
    main model predicts the trigger class for that fix, the fix model is
    called to refine the answer.
    """

    def __init__(self, weights_path: str | Path, device: Optional[str] = None,
                 image_size: int = 224, strict: bool = True,
                 fix_dir: Optional[str | Path] = None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.transform = _build_eval_transform(image_size)
        self.fix_dir = Path(fix_dir) if fix_dir else None
        self._fix_models: dict[str, dict] = {}      # trigger_class_name -> {model, class_names, ...}
        self._spatial_lookup_cache: dict[Path, dict] = {}
        self.stagewise_models: dict[str, torch.nn.Module] = {}
        self.stagewise_class_names: dict[str, list[str]] = {}

        # Stagewise short-circuit: a directory of task subdirs, or a single
        # checkpoint whose payload metadata says architecture="stagewise".
        stagewise_dir = self._maybe_resolve_stagewise_dir(self.weights_path)
        if stagewise_dir is not None:
            self._init_stagewise(stagewise_dir, strict=strict)
            if self.fix_dir is not None:
                self._load_fix_models()
            return

        payload = torch.load(self.weights_path, map_location=self.device)
        state_dict = _extract_state_dict(payload)

        architecture = _detect_architecture(state_dict)
        backbone = _detect_backbone(state_dict)
        head = _detect_head(state_dict, architecture)
        spatial_dim = _detect_spatial_dim(state_dict)
        use_spatial, use_shape = _spatial_dim_to_flags(spatial_dim)

        if architecture == "flat":
            num_classes = _detect_num_classes(state_dict, "flat")
            model = _build_flat_model(backbone, num_classes, mlp_head=(head == "mlp"))
            class_names = ALL_SUBTYPES[:num_classes]
        else:
            num_classes = sum(len(cfg.SUBTYPE_MAP[lin]) for lin in cfg.LINEAGES)
            model = _build_e2e_model(backbone, mlp_head=(head == "mlp"),
                                     spatial_dim=spatial_dim)
            class_names = ALL_SUBTYPES

        # Lenient load: optional aux heads (added in later experiments) may be
        # missing from older flat checkpoints; that's fine for inference.
        try:
            model.load_state_dict(state_dict, strict=strict)
        except RuntimeError:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            allowed_missing_prefixes = (
                "aux_immune_stromal_head.",
                "aux_tumour_stromal_head.",
                "flat_head.",
            )
            bad = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
            if bad or unexpected:
                raise RuntimeError(
                    f"Failed to load {self.weights_path}\n"
                    f"  missing (unexplained): {bad}\n"
                    f"  unexpected: {unexpected}"
                )

        self.model = model.to(self.device).eval()
        self.info = ModelInfo(
            architecture=architecture,
            backbone=backbone,
            head=head,
            use_spatial=use_spatial,
            use_shape=use_shape,
            spatial_dim=spatial_dim,
            num_classes=num_classes,
            class_names=class_names,
        )

        # Optional: load fix models for cascade refinement.
        if self.fix_dir is not None:
            self._load_fix_models()

    # ----------------------------- stagewise -----------------------------

    @staticmethod
    def _maybe_resolve_stagewise_dir(path: Path) -> Optional[Path]:
        """Return the parent directory containing 4 stagewise task subdirs, else None.

        Accepts either:
          - a directory containing l1_lineage/, l2_tumour/, l2_immune/, l2_stromal/
          - a single .pt file whose payload says architecture="stagewise"
            (the parent's parent is then returned, e.g. .../stagewise/l1_lineage/best.pt
            → .../stagewise/)
        """
        if path.is_dir():
            if all((path / t).is_dir() for t in STAGEWISE_TASKS):
                return path
            return None
        # File: peek at the payload metadata.
        try:
            payload = torch.load(path, map_location="cpu")
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("architecture") != "stagewise":
            return None
        # task subdir is path.parent (e.g. l1_lineage), the stagewise dir is its parent.
        stagewise_dir = path.parent.parent
        if all((stagewise_dir / t).is_dir() for t in STAGEWISE_TASKS):
            return stagewise_dir
        # Fall back: maybe the user passed a checkpoint directly inside the
        # stagewise root (unusual layout) — treat the parent as stagewise root.
        if all((path.parent / t).is_dir() for t in STAGEWISE_TASKS):
            return path.parent
        raise FileNotFoundError(
            f"Stagewise checkpoint at {path} but could not locate sibling task "
            f"directories ({STAGEWISE_TASKS}) under {stagewise_dir} or {path.parent}."
        )

    def _init_stagewise(self, stagewise_dir: Path, strict: bool = True) -> None:
        """Load all 4 stagewise heads into self.stagewise_models."""
        from pipeline.stagewise.model import create_stagewise_model

        head_class_counts: dict[str, int] = {}
        for task in STAGEWISE_TASKS:
            ckpt_path = stagewise_dir / task / "best_checkpoint.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing stagewise checkpoint: {ckpt_path}")
            payload = torch.load(ckpt_path, map_location=self.device)
            num_classes = payload["num_classes"]
            class_names = payload["class_names"]
            model = create_stagewise_model(num_classes=num_classes)
            model.load_state_dict(payload["model_state"], strict=strict)
            model = model.to(self.device).eval()
            self.stagewise_models[task] = model
            self.stagewise_class_names[task] = list(class_names)
            head_class_counts[task] = num_classes

        # Cross-check L1 class order matches cfg.LINEAGES expectation —
        # otherwise lineage→l2 routing breaks.
        l1_names = self.stagewise_class_names["l1_lineage"]
        if set(l1_names) != set(STAGEWISE_L2_BY_LINEAGE):
            raise RuntimeError(
                f"L1 class names {l1_names} don't match expected lineages "
                f"{list(STAGEWISE_L2_BY_LINEAGE)} — cannot chain stagewise inference."
            )
        # Build the flat 13-class list in cfg order: Tumour, Immune, Stromal subtypes.
        flat_class_names = []
        for lineage in cfg.LINEAGES:
            task = STAGEWISE_L2_BY_LINEAGE[lineage]
            flat_class_names.extend(self.stagewise_class_names[task])

        self.info = ModelInfo(
            architecture="stagewise",
            backbone="resnet",
            head="linear",
            use_spatial=False,
            use_shape=False,
            spatial_dim=0,
            num_classes=sum(head_class_counts[t] for t in ("l2_tumour", "l2_immune", "l2_stromal")),
            class_names=flat_class_names,
        )
        # `self.model` is unused in stagewise mode; alias to the L1 head for any
        # callers that introspect it.
        self.model = self.stagewise_models["l1_lineage"]
        self._stagewise_dir = stagewise_dir

    def _load_fix_models(self):
        """Scan fix_dir for saved_models/fix/<name>_<backbone>/best_checkpoint.pt files.

        Plan A multi-trigger support: configs.py is the source of truth for which
        main-prediction classes route to which fix model. A single trained fix
        checkpoint can serve multiple triggers (e.g. fix_invasive_tumor handles
        both "Invasive_Tumor" and "Prolif_Invasive_Tumor" main predictions).
        """
        from pipeline.fix.model import create_fix_model
        try:
            from pipeline.fix.configs import FIX_CONFIGS
        except ImportError:
            FIX_CONFIGS = {}

        if not self.fix_dir.exists():
            print(f"WARNING: fix_dir {self.fix_dir} does not exist — no cascade.",
                  file=sys.stderr)
            return
        for sub in sorted(self.fix_dir.iterdir()):
            if not sub.is_dir():
                continue
            ckpt = sub / "best_checkpoint.pt"
            if not ckpt.exists():
                continue
            payload = torch.load(ckpt, map_location=self.device)
            # Saved checkpoint has metadata: fix_name, fix_classes, trigger, backbone, head.
            primary_trigger = payload.get("trigger")
            fix_classes = payload.get("fix_classes")
            backbone = payload.get("backbone", "vit")
            head = payload.get("head", "linear")
            fix_name = payload.get("fix_name", sub.name)
            if primary_trigger is None or not fix_classes:
                print(f"WARNING: {ckpt} is missing trigger/fix_classes metadata — skipping.",
                      file=sys.stderr)
                continue

            # Source-of-truth lookup: configs.py is authoritative for which
            # triggers route to this fix model. This lets users disable a
            # trigger by removing it from the configs list (e.g. drop
            # "Invasive_Tumor" to keep only Plan A's Prolif trigger).
            # Only fall back to the checkpoint's primary_trigger when configs
            # has no entry for this fix_name.
            if fix_name in FIX_CONFIGS:
                cfg_trigger = FIX_CONFIGS[fix_name]["trigger"]
                triggers = [cfg_trigger] if isinstance(cfg_trigger, str) else list(cfg_trigger)
            else:
                triggers = [primary_trigger]

            fix_model = create_fix_model(
                backbone, num_classes=len(fix_classes), mlp_head=(head == "mlp"),
            ).to(self.device)
            fix_model.load_state_dict(payload["model_state"])
            fix_model.eval()
            bundle = {
                "model": fix_model,
                "class_names": fix_classes,
                "fix_name": fix_name,
                "weights": ckpt,
                "triggers": triggers,
            }
            for t in triggers:
                self._fix_models[t] = bundle
            extra = f" (+{len(triggers)-1} aliased trigger{'s' if len(triggers) > 2 else ''})" \
                if len(triggers) > 1 else ""
            print(f"Loaded fix model '{fix_name}' triggers={triggers}{extra} from {ckpt}",
                  file=sys.stderr)

    # ----------------------------- public API -----------------------------

    def summary(self) -> str:
        i = self.info
        extra = []
        if i.use_spatial:
            extra.append(f"spatial neighbour features ({SPATIAL_FEATURE_DIM}-dim)")
        if i.use_shape:
            extra.append(f"shape features ({SHAPE_FEATURE_DIM}-dim)")
        extra_s = " + ".join(extra) if extra else "no spatial/shape features"
        fix_info = f", fix_models={list(self._fix_models)}" if self._fix_models else ""
        stagewise_info = ""
        if i.architecture == "stagewise":
            counts = {t: len(self.stagewise_class_names[t]) for t in STAGEWISE_TASKS}
            stagewise_info = f", stagewise_heads={counts}"
        return (
            f"CellTypePredictor("
            f"architecture={i.architecture}, backbone={i.backbone}, head={i.head}, "
            f"num_classes={i.num_classes}, device={self.device}, "
            f"extras=[{extra_s}]{fix_info}{stagewise_info})"
        )

    def _refine_with_fix(self, image_tensor: torch.Tensor, trigger_class: str) -> Optional[dict]:
        """If a fix model exists for `trigger_class`, run it on the image and return
        a refined result; otherwise return None.
        """
        if trigger_class not in self._fix_models:
            return None
        bundle = self._fix_models[trigger_class]
        model = bundle["model"]
        class_names = bundle["class_names"]
        with torch.no_grad():
            logits = model(image_tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(probs.argmax())
        return {
            "fix_name": bundle["fix_name"],
            "trigger": trigger_class,
            "refined_class": class_names[idx],
            "refined_confidence": float(probs[idx]),
            "fix_class_probs": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
        }

    def predict(
        self,
        image: str | Path | Image.Image,
        spatial: Optional[Sequence[float]] = None,
        cell_id: Optional[int] = None,
        cbr_path: Optional[str | Path] = None,
        return_top_k: int = 3,
    ) -> dict:
        """Predict the cell type for a single image.

        Args:
            image: file path, Path, or already-loaded PIL.Image
            spatial: pre-computed spatial vector (length must match self.info.spatial_dim).
                     Required if the model uses spatial features and cell_id is not given.
            cell_id: integer cell id matching cbr.csv's cell_id column. Used to auto-compute
                     the spatial vector via build_spatial_feature_lookup.
            cbr_path: path to cbr.csv (defaults to Data/metadata_code/cbr.csv).
            return_top_k: how many top predictions to include in the result.
        """
        x = self._preprocess_image(image).to(self.device)
        spatial_tensor = self._resolve_spatial(spatial, cell_id, cbr_path)

        with torch.no_grad():
            if self.info.architecture == "flat":
                logits = self.model(x)                       # (1, num_classes)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                pred_idx = int(probs.argmax())
                main_pred_class = self.info.class_names[pred_idx]
                result = self._flat_result(probs, pred_idx, return_top_k)
            elif self.info.architecture == "stagewise":
                # L1 → pick lineage → run that lineage's L2 head.
                l1_logits = self.stagewise_models["l1_lineage"](x)
                l1_probs = F.softmax(l1_logits, dim=1)[0].cpu().numpy()
                l1_class_names = self.stagewise_class_names["l1_lineage"]
                l1_idx = int(l1_probs.argmax())
                lineage_name = l1_class_names[l1_idx]
                lineage_probs_in_cfg_order = np.array(
                    [l1_probs[l1_class_names.index(lin)] for lin in cfg.LINEAGES],
                    dtype=np.float32,
                )

                l2_task = STAGEWISE_L2_BY_LINEAGE[lineage_name]
                l2_logits = self.stagewise_models[l2_task](x)
                l2_probs = F.softmax(l2_logits, dim=1)[0].cpu().numpy()
                l2_class_names = self.stagewise_class_names[l2_task]
                sub_local_idx = int(l2_probs.argmax())
                main_pred_class = l2_class_names[sub_local_idx]

                result = self._stagewise_result(
                    lineage_probs_in_cfg_order, lineage_name,
                    l2_probs, l2_class_names, sub_local_idx, main_pred_class,
                    return_top_k,
                )
            else:
                # e2e_hierarchical
                outputs = self.model(x, spatial=spatial_tensor)  # dict
                lineage_logits = outputs["lineage"][0]
                lineage_probs = F.softmax(lineage_logits, dim=0).cpu().numpy()
                lineage_idx = int(lineage_probs.argmax())
                lineage_name = cfg.LINEAGES[lineage_idx]

                head_name = f"lineage_{lineage_idx}"
                sub_logits = outputs["subtype_logits"][head_name][0]
                sub_probs = F.softmax(sub_logits, dim=0).cpu().numpy()
                sub_local_idx = int(sub_probs.argmax())

                main_pred_class = cfg.SUBTYPE_MAP[lineage_name][sub_local_idx]
                result = self._e2e_result(
                    lineage_probs, lineage_idx, lineage_name,
                    sub_probs, sub_local_idx, main_pred_class,
                    return_top_k,
                )

        # Cascade refinement: if a fix model exists for the main prediction,
        # run it and replace the headline prediction.
        fix_result = self._refine_with_fix(x, main_pred_class) if self._fix_models else None
        if fix_result is not None:
            result["main_predicted_class"] = main_pred_class
            result["main_confidence"] = result["confidence"]
            result["predicted_class"] = fix_result["refined_class"]
            result["confidence"] = fix_result["refined_confidence"]
            result["fix_applied"] = fix_result
        else:
            result["fix_applied"] = None

        return result

    # ---------------------------- internals ----------------------------

    def _preprocess_image(self, image) -> torch.Tensor:
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError(f"image must be path or PIL.Image, got {type(image)}")
        return self.transform(image).unsqueeze(0)            # (1, 3, H, W)

    def _resolve_spatial(self, spatial, cell_id, cbr_path) -> torch.Tensor:
        if self.info.spatial_dim == 0:
            # Model doesn't use spatial features; pass an empty tensor (e2e forward
            # ignores it when spatial_dim==0).
            return torch.zeros(1, 0, device=self.device)

        if spatial is not None:
            arr = np.asarray(spatial, dtype=np.float32)
            if arr.shape != (self.info.spatial_dim,):
                raise ValueError(
                    f"spatial must have shape ({self.info.spatial_dim},), got {arr.shape}. "
                    f"Model was trained with use_spatial={self.info.use_spatial}, "
                    f"use_shape={self.info.use_shape}."
                )
            return torch.from_numpy(arr).unsqueeze(0).to(self.device)

        if cell_id is not None:
            return self._lookup_spatial(cell_id, cbr_path)

        # No spatial info supplied — fall back to zeros and warn.
        print(
            f"WARNING: model expects spatial_dim={self.info.spatial_dim} but no spatial / "
            f"cell_id was supplied. Using zero vector — predictions will be degraded.",
            file=sys.stderr,
        )
        zeros = np.zeros(self.info.spatial_dim, dtype=np.float32)
        return torch.from_numpy(zeros).unsqueeze(0).to(self.device)

    def _lookup_spatial(self, cell_id: int, cbr_path) -> torch.Tensor:
        cbr_path = Path(cbr_path) if cbr_path else (cfg.DATA_ROOT / "metadata_code" / "cbr.csv")
        if not cbr_path.exists():
            raise FileNotFoundError(f"cbr.csv not found at {cbr_path}")

        if cbr_path not in self._spatial_lookup_cache:
            self._spatial_lookup_cache[cbr_path] = build_spatial_feature_lookup(cbr_path)
        lookup = self._spatial_lookup_cache[cbr_path]

        # Compose the (spatial 5 + shape 7 / subset) vector based on what model expects.
        parts = []
        if self.info.use_spatial:
            parts.append(lookup.get(int(cell_id), zero_features()))
        if self.info.use_shape:
            # Shape features need cbr boundary vertices — currently no in-memory lookup.
            # Fall back to zeros until the APP supplies them explicitly via `spatial=`.
            print(
                f"WARNING: shape features requested but no in-memory shape lookup is wired "
                f"up via cell_id. Pass `spatial=` directly to include shape features. "
                f"Using zero shape features for now.",
                file=sys.stderr,
            )
            parts.append(zero_shape_features())
        if not parts:
            return torch.zeros(1, 0, device=self.device)
        vec = np.concatenate(parts).astype(np.float32)
        return torch.from_numpy(vec).unsqueeze(0).to(self.device)

    def _flat_result(self, probs, pred_idx, k):
        order = np.argsort(probs)[::-1][:k]
        return {
            "predicted_class": self.info.class_names[pred_idx],
            "confidence": float(probs[pred_idx]),
            "top_k": [
                {"class": self.info.class_names[int(i)], "prob": float(probs[i])}
                for i in order
            ],
            "all_probs": {self.info.class_names[i]: float(probs[i])
                          for i in range(len(self.info.class_names))},
            "model_info": self.info.__dict__,
        }

    def _e2e_result(self, lineage_probs, lineage_idx, lineage_name,
                    sub_probs, sub_local_idx, sub_name, k):
        # Joint probability ranking across all 13 subtypes for top-k.
        joint = []
        for li, lin in enumerate(cfg.LINEAGES):
            for si, sub in enumerate(cfg.SUBTYPE_MAP[lin]):
                # P(lineage) * P(sub | lineage). Note sub_probs is for predicted-lineage's head only,
                # so use the per-head softmax for that lineage. We approximate with the predicted
                # lineage's head probs only — full enumeration would need all heads' probs.
                if li == lineage_idx:
                    joint.append((lin, sub, float(lineage_probs[li] * sub_probs[si])))
                else:
                    # Other lineages' subtypes can't be ranked precisely without their head probs,
                    # but P(other_lineage) is small after softmax — skip them in top_k.
                    pass
        joint.sort(key=lambda t: t[2], reverse=True)
        return {
            "predicted_class": sub_name,
            "confidence": float(sub_probs[sub_local_idx]),
            "lineage": lineage_name,
            "lineage_confidence": float(lineage_probs[lineage_idx]),
            "lineage_probs": {cfg.LINEAGES[i]: float(p)
                              for i, p in enumerate(lineage_probs)},
            "subtype_probs_within_predicted_lineage": {
                cfg.SUBTYPE_MAP[lineage_name][i]: float(sub_probs[i])
                for i in range(len(sub_probs))
            },
            "top_k_within_lineage": [
                {"class": s, "lineage": lineage_name, "joint_prob": p}
                for (_, s, p) in joint[:k]
            ],
            "model_info": self.info.__dict__,
        }

    def _stagewise_result(self, lineage_probs, lineage_name,
                          sub_probs, sub_class_names, sub_local_idx, sub_name, k):
        """Format a stagewise prediction the same way as the e2e result so that
        downstream code (e.g. the App) only has to branch on a single key set."""
        order = np.argsort(sub_probs)[::-1][:k]
        return {
            "predicted_class": sub_name,
            "confidence": float(sub_probs[sub_local_idx]),
            "lineage": lineage_name,
            "lineage_confidence": float(lineage_probs[cfg.LINEAGES.index(lineage_name)]),
            "lineage_probs": {lin: float(lineage_probs[i])
                              for i, lin in enumerate(cfg.LINEAGES)},
            "subtype_probs_within_predicted_lineage": {
                sub_class_names[i]: float(sub_probs[i])
                for i in range(len(sub_probs))
            },
            "top_k_within_lineage": [
                {"class": sub_class_names[int(i)], "lineage": lineage_name,
                 "joint_prob": float(lineage_probs[cfg.LINEAGES.index(lineage_name)] * sub_probs[i])}
                for i in order
            ],
            "model_info": self.info.__dict__,
        }


# --------------------------------- CLI ---------------------------------

def main():
    p = argparse.ArgumentParser(description="Predict the cell type of a single H&E patch.")
    p.add_argument("--weights", required=True, help="Path to best_checkpoint.pt")
    p.add_argument("--image", required=True, help="Path to a 224x224 (or larger) cell crop")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--spatial", type=float, nargs="+", default=None,
                   help="Pre-computed spatial vector (length must match model's spatial_dim).")
    p.add_argument("--cell-id", type=int, default=None,
                   help="Cell id (must match cbr.csv) for auto-computed spatial features.")
    p.add_argument("--cbr-path", default=None,
                   help="Path to cbr.csv (defaults to Data/metadata_code/cbr.csv).")
    p.add_argument("--fix-dir", default=None,
                   help="Directory containing fix-model checkpoints "
                        "(e.g. saved_models/fix). When set, enables cascade refinement.")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text.")
    args = p.parse_args()

    pred = CellTypePredictor(args.weights, device=args.device, fix_dir=args.fix_dir)
    print(pred.summary(), file=sys.stderr)

    out = pred.predict(
        args.image,
        spatial=args.spatial,
        cell_id=args.cell_id,
        cbr_path=args.cbr_path,
        return_top_k=args.top_k,
    )

    if args.json:
        import json
        # ModelInfo's class_names is a list; everything else is JSON-friendly.
        out_safe = {**out, "model_info": {**out["model_info"]}}
        print(json.dumps(out_safe, indent=2))
        return

    print(f"\nPredicted: {out['predicted_class']}  (confidence={out['confidence']:.3f})")
    if out.get("fix_applied"):
        fa = out["fix_applied"]
        print(f"  ↳ refined by fix model '{fa['fix_name']}' (trigger='{fa['trigger']}')")
        print(f"    main predicted: {out['main_predicted_class']} (conf={out['main_confidence']:.3f})")
        print("    fix-class probs:")
        for k, v in fa["fix_class_probs"].items():
            print(f"      {k:<25s}  {v:.3f}")
    if "lineage" in out:
        print(f"Lineage:   {out['lineage']}  (confidence={out['lineage_confidence']:.3f})")
        print("\nLineage probabilities:")
        for k, v in out["lineage_probs"].items():
            print(f"  {k:<10s}  {v:.3f}")
        print(f"\nSubtypes within predicted lineage ({out['lineage']}):")
        for k, v in out["subtype_probs_within_predicted_lineage"].items():
            print(f"  {k:<25s}  {v:.3f}")
    else:
        print("\nTop-K classes:")
        for entry in out["top_k"]:
            print(f"  {entry['class']:<25s}  {entry['prob']:.3f}")


if __name__ == "__main__":
    main()
