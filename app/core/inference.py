"""Predictor interface. UI only ever calls predict()."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .config import DEVICE, IMAGE_SIZE
from .registry import ModelEntry, get_entry
from .types import (
    BackboneKind,
    NUM_SUBTYPES,
    PipelineKind,
    PredictionResult,
    SUBTYPE_OFFSETS,
    lineage_of_subtype,
)


# Standard ImageNet normalisation; Phikon was trained with this and the
# foundation_loader does not bundle a custom processor.
_PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class Predictor(ABC):
    """One instance per (pipeline, backbone)."""

    def __init__(self, entry: ModelEntry, *, aux_fusion_threshold: float = 0.0):
        self.entry = entry
        # Hard Imm↔Str aux fusion threshold. 0 disables (Phikon deployment default).
        # 0.10–0.15 is the safe range; >0.20 hurts Endothelial (E2E_PLAN_13CLS.md:426).
        self.aux_fusion_threshold = float(aux_fusion_threshold)

    @abstractmethod
    def predict(self, image: Image.Image, with_cam: bool = True) -> PredictionResult:
        ...


class MockPredictor(Predictor):
    """Fake but stable outputs. Same image -> same prediction.

    Lets us click through the UI before any real checkpoint exists.
    """

    def predict(self, image: Image.Image, with_cam: bool = True,
                **_unused) -> PredictionResult:
        rng = np.random.default_rng(seed=hash(image.tobytes()) % (2**32))

        lineage_logits = rng.normal(size=3)
        lineage_probs = _softmax(lineage_logits)

        subtype_logits = rng.normal(size=NUM_SUBTYPES)
        subtype_probs = _softmax(subtype_logits)

        subtype_pred = int(subtype_probs.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        cam = None
        if with_cam:
            h, w = 224, 224
            cam = rng.random(size=(h, w)).astype(np.float32)
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        result = PredictionResult(
            lineage_probs=lineage_probs,
            subtype_probs_global=subtype_probs,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(subtype_probs[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={"mock": True},
        )
        result.validate()
        return result


# ---- Real predictors ------------------------------------------------------


class E2EPredictor(Predictor):
    """End-to-end hierarchical model (lineage head + 3 subtype heads + flat aux).

    Image-only mode: spatial features are zeroed if the model has a spatial
    encoder. For the phikon EMA checkpoint this matches the 0.5878-acc
    "image-only" eval row in MODEL_DEPLOYMENT.md.
    """

    def predict(self, image: Image.Image, with_cam: bool = True,
                cell_id: Optional[int] = None,
                spatial_vec: Optional[np.ndarray] = None) -> PredictionResult:
        from .model_loader import load_for_entry, load_spatial_lookup

        model = load_for_entry(self.entry)

        x = _PREPROCESS(image).unsqueeze(0).to(DEVICE)

        # Resolve spatial input. Priority: explicit `spatial_vec` > cell_id lookup
        # > zeros (model auto-fills if spatial_dim > 0).
        spatial_used = False
        spatial_t = None
        model_spatial_dim = int(getattr(model, "spatial_dim", 0))
        if model_spatial_dim > 0:
            if spatial_vec is not None:
                spatial_t = torch.from_numpy(np.asarray(spatial_vec, dtype=np.float32)
                                             ).unsqueeze(0).to(DEVICE)
                spatial_used = True
            elif cell_id is not None:
                lookup = load_spatial_lookup()
                vec = lookup.get(int(cell_id)) if lookup else None
                if vec is not None:
                    spatial_t = torch.from_numpy(np.asarray(vec, dtype=np.float32)
                                                 ).unsqueeze(0).to(DEVICE)
                    spatial_used = True

        with torch.no_grad():
            if spatial_t is not None:
                out = model(x, spatial=spatial_t)
            else:
                out = model(x)   # spatial=None → model auto-zeros if spatial_dim > 0

        lineage_logits = out["lineage"][0].cpu().numpy()       # (3,)
        flat_logits = out["flat_logits"][0].cpu().numpy()      # (13,)
        # subtype_logits is a dict of {"lineage_0": (1,4), "lineage_1": (1,4), "lineage_2": (1,5)}
        subtype_logits = {k: v[0].cpu().numpy() for k, v in out["subtype_logits"].items()}

        # Optional Imm↔Str aux fusion: nudge lineage_logits when |P(Imm)-P(Str)| < threshold.
        aux_used = False
        if self.aux_fusion_threshold > 0 and "aux_immune_stromal" in out:
            aux_logits = out["aux_immune_stromal"][0].cpu().numpy()    # (2,)
            lineage_logits, aux_used = _apply_aux_imm_str(
                lineage_logits, aux_logits, threshold=self.aux_fusion_threshold,
            )

        lineage_probs, subtype_probs_global = _hierarchical_probs(
            lineage_logits=lineage_logits,
            subtype_logits=subtype_logits,
            flat_logits=flat_logits if self.entry.flat_blend_weight > 0 else None,
            routing=self.entry.routing,
            flat_blend_weight=self.entry.flat_blend_weight,
        )

        subtype_pred = int(subtype_probs_global.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        cam = (_compute_cam(model, x, target_lineage=lineage_pred,
                            backbone=self.entry.backbone)
               if with_cam else None)

        result = PredictionResult(
            lineage_probs=lineage_probs,
            subtype_probs_global=subtype_probs_global,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(subtype_probs_global[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={
                "routing": self.entry.routing,
                "flat_blend": self.entry.flat_blend_weight,
                "aux_threshold": self.aux_fusion_threshold,
                "aux_fired": aux_used,
                "spatial_used": spatial_used,
                "spatial_dim": model_spatial_dim,
            },
        )
        result.validate()
        return result


class StagewisePredictor(Predictor):
    """Chained stagewise: L1 picks the lineage, the matching L2 head picks the
    subtype. We use *soft* routing — keep all three L2 heads' subtype probs
    and combine via P(global) = P(lineage) × P(subtype | lineage). This is
    strictly better than hard argmax and matches the e2e soft-routing path.

    Jianhao trained with alphabetical class ordering, which doesn't match the
    project canonical SUBTYPES_FLAT order. We permute every head's output
    immediately after forward so downstream code can stay in canonical order.
    """

    # Jianhao's L1: [Immune=0, Stromal=1, Tumour=2]
    # Canonical:    [Tumour=0, Immune=1, Stromal=2]
    # canonical[i] = jianhao[_L1_PERM[i]]
    _L1_PERM = (2, 0, 1)
    # Jianhao L2 Tumour: [DCIS_1, DCIS_2, Invasive_Tumor, Prolif_Invasive_Tumor]
    # Canonical (SUBTYPES_FLAT[0:4]): [Invasive_Tumor, Prolif_Invasive_Tumor, DCIS_1, DCIS_2]
    _L2_TUMOUR_PERM = (2, 3, 0, 1)
    # Jianhao L2 Immune: [B_Cells, Macrophages_1, Macrophages_2, T_Cells]
    # Canonical (SUBTYPES_FLAT[4:8]): [T_Cells, B_Cells, Macrophages_1, Macrophages_2]
    _L2_IMMUNE_PERM = (3, 0, 1, 2)
    # Jianhao L2 Stromal: alphabetical happens to match SUBTYPES_FLAT[8:13].
    _L2_STROMAL_PERM = (0, 1, 2, 3, 4)

    def predict(self, image: Image.Image, with_cam: bool = True,
                cell_id: Optional[int] = None,
                spatial_vec: Optional[np.ndarray] = None,
                **_unused) -> PredictionResult:
        from .model_loader import load_for_entry, load_spatial_lookup

        models = load_for_entry(self.entry)   # dict: l1, tumour, immune, stromal

        x = _PREPROCESS(image).unsqueeze(0).to(DEVICE)

        # Resolve spatial input (same priority order as E2EPredictor):
        # explicit `spatial_vec` > cell_id lookup > None (model auto-zeros).
        # Each L1/L2 sub-model has its own optional spatial encoder; we feed
        # the same vector to all four. If a given sub-model was trained
        # without spatial (Jianhao baseline), `spatial=...` is silently
        # ignored by the forward signature.
        spatial_t = None
        spatial_used = False
        if spatial_vec is not None:
            spatial_t = torch.from_numpy(np.asarray(spatial_vec, dtype=np.float32)
                                         ).unsqueeze(0).to(DEVICE)
            spatial_used = True
        elif cell_id is not None:
            lookup = load_spatial_lookup()
            vec = lookup.get(int(cell_id)) if lookup else None
            if vec is not None:
                spatial_t = torch.from_numpy(np.asarray(vec, dtype=np.float32)
                                             ).unsqueeze(0).to(DEVICE)
                spatial_used = True

        def _run(name: str):
            m = models[name]
            if spatial_t is not None and getattr(m, "spatial_dim", 0) > 0:
                return m(x, spatial=spatial_t)[0].cpu().numpy()
            return m(x)[0].cpu().numpy()

        with torch.no_grad():
            l1_raw = _run("l1")
            tum_raw = _run("tumour")
            imm_raw = _run("immune")
            str_raw = _run("stromal")

        # Permute every head into canonical order so the rest of the function
        # can treat indices the same way E2EPredictor does.
        l1_logits = l1_raw[list(self._L1_PERM)]
        tum_logits = tum_raw[list(self._L2_TUMOUR_PERM)]
        imm_logits = imm_raw[list(self._L2_IMMUNE_PERM)]
        str_logits = str_raw[list(self._L2_STROMAL_PERM)]

        lineage_probs = _softmax(l1_logits)
        global_probs = np.zeros(NUM_SUBTYPES, dtype=np.float64)
        for lin_idx, (start, head_logits) in enumerate(
            zip(SUBTYPE_OFFSETS, [tum_logits, imm_logits, str_logits])
        ):
            head_probs = _softmax(head_logits)
            k = head_probs.shape[0]
            global_probs[start:start + k] = lineage_probs[lin_idx] * head_probs
        s = global_probs.sum()
        if s > 0:
            global_probs = global_probs / s

        subtype_pred = int(global_probs.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        # CAM target = L1 model (the gate) targeting the predicted lineage.
        # Map canonical lineage_pred (Tum=0, Imm=1, Str=2) back to Jianhao's
        # alphabetical L1 output index (Imm=0, Str=1, Tum=2): canonical[i] =
        # jianhao[_L1_PERM[i]], so the head index for `lineage_pred` is
        # _L1_PERM[lineage_pred].
        cam = None
        if with_cam:
            jianhao_target = self._L1_PERM[lineage_pred]
            backbone_kind = _detect_stagewise_backbone(models["l1"])
            cam = _compute_cam(models["l1"], x, target_lineage=jianhao_target,
                               backbone=backbone_kind)

        result = PredictionResult(
            lineage_probs=lineage_probs.astype(np.float64),
            subtype_probs_global=global_probs,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(global_probs[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={
                "routing": "soft",
                "spatial_used": spatial_used,
            },
        )
        result.validate()
        return result


class FlatPredictor(Predictor):
    """Single ViT softmax over 13 subtypes. Lineage probs are derived by
    summing each lineage's subtype mass; lineage_pred = lineage_of_subtype
    of the argmax. Score-CAM targets the predicted subtype index."""

    def predict(self, image: Image.Image, with_cam: bool = True,
                **_unused) -> PredictionResult:
        from .model_loader import load_for_entry

        model = load_for_entry(self.entry)
        x = _PREPROCESS(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(x)[0].cpu().numpy()           # (13,)
        probs = _softmax(logits)
        subtype_pred = int(probs.argmax())
        lineage_pred = lineage_of_subtype(subtype_pred)

        # Per-lineage probability mass (Tum 0:4, Imm 4:8, Str 8:13).
        lineage_probs = np.array([
            probs[SUBTYPE_OFFSETS[0]:SUBTYPE_OFFSETS[1]].sum(),
            probs[SUBTYPE_OFFSETS[1]:SUBTYPE_OFFSETS[2]].sum(),
            probs[SUBTYPE_OFFSETS[2]:].sum(),
        ], dtype=np.float64)
        lineage_probs = lineage_probs / max(lineage_probs.sum(), 1e-12)

        cam = (_compute_cam(model, x, target_lineage=subtype_pred,
                            backbone=self.entry.backbone)
               if with_cam else None)

        result = PredictionResult(
            lineage_probs=lineage_probs,
            subtype_probs_global=probs,
            lineage_pred=lineage_pred,
            subtype_pred=subtype_pred,
            confidence=float(probs[subtype_pred]),
            cam=cam,
            backbone=self.entry.backbone,
            pipeline=self.entry.pipeline,
            extras={"flat": True},
        )
        result.validate()
        return result


_PREDICTOR_CLASSES = {
    "e2e": E2EPredictor,
    "stagewise": StagewisePredictor,
    "flat": FlatPredictor,
}


def get_predictor(
    pipeline: PipelineKind,
    backbone: BackboneKind,
    *,
    use_mock: bool = False,
    aux_fusion_threshold: float = 0.0,
) -> Predictor:
    """Pick a predictor. Set use_mock=True to bypass real models."""
    entry = get_entry(pipeline, backbone)
    if use_mock:
        return MockPredictor(entry, aux_fusion_threshold=aux_fusion_threshold)
    cls = _PREDICTOR_CLASSES[pipeline]
    return cls(entry, aux_fusion_threshold=aux_fusion_threshold)


# ---- Internals ------------------------------------------------------------


# LINEAGES order: ("Tumour", "Immune", "Stromal") — see types.py
_IMM_IDX = 1
_STR_IDX = 2


def _apply_aux_imm_str(
    lineage_logits: np.ndarray,
    aux_logits: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, bool]:
    """Single-sample hard aux fusion. Mirrors the batched logic in
    pipeline.e2e.run_evaluation._apply_aux_fusion (mode='hard').

    If the main head's prediction is Imm or Str AND the margin
    |P(Imm)-P(Str)| is below threshold, override the lineage argmax to
    follow the aux head's vote. Otherwise return logits unchanged.
    """
    main_pred = int(lineage_logits.argmax())
    if main_pred not in (_IMM_IDX, _STR_IDX):
        return lineage_logits, False
    main_probs = _softmax(lineage_logits)
    margin = abs(main_probs[_IMM_IDX] - main_probs[_STR_IDX])
    if margin >= threshold:
        return lineage_logits, False
    aux_pick = _IMM_IDX if int(aux_logits.argmax()) == 0 else _STR_IDX
    fused = lineage_logits.copy()
    fused[aux_pick] = fused.max() + 5.0
    return fused, True


def _detect_stagewise_backbone(l1_model) -> BackboneKind:
    """Stagewise quartet's L1 may be vanilla torchvision ResNet18, the project's
    StagewiseViT, or _ResNet18Spatial. Pick the right CAM dispatch."""
    import torchvision.models as tv_models
    from pipeline.stagewise.model import StagewiseViT, _ResNet18Spatial, _ResNet18L1Aux
    if isinstance(l1_model, (tv_models.ResNet, _ResNet18Spatial, _ResNet18L1Aux)):
        return "resnet"
    if isinstance(l1_model, StagewiseViT):
        return "vit"
    return "resnet"   # safest default


def _compute_cam(model, x: torch.Tensor, target_lineage: int,
                 backbone: BackboneKind) -> np.ndarray:
    """Pick the right saliency method based on backbone kind.

    - **ViT / Phikon** → Attention Rollout (Abnar & Zuidema 2020) over all
      transformer blocks. Score-CAM at the patch-embed layer was empirically
      indistinguishable from chance because that layer is not class-
      discriminative; rollout uses the deep self-attention machinery instead.
    - **ResNet / MobileNet** → Grad-CAM (gradient-based, fast on CNN stacks;
      the spatial conv feature map at the last block is well-formed).

    Returns a (224, 224) float32 array in [0, 1] for the predicted lineage.
    """
    if backbone in ("phikon", "uni", "vit", "virchow2"):
        from pipeline.lib.evaluation.attention_rollout import attention_rollout
        cam, _ = attention_rollout(model, x, target_index=target_lineage)
        return cam.astype(np.float32)

    # ResNet / MobileNet: Grad-CAM at the last conv block.
    from pipeline.lib.evaluation.gradcam import GradCAM, select_target_layer
    model_name = {"resnet": "resnet", "mobilenet": "mobilenet"}[backbone]
    target_layer = select_target_layer(model, model_name)
    cam_fn = GradCAM(model, target_layer)
    try:
        cam, _ = cam_fn(x, target_index=target_lineage)
    finally:
        cam_fn.release()

    # Grad-CAM returns the target layer's native spatial dims (e.g. 7×7 for
    # ResNet18 layer4). Upsample to 224×224 so the focus-rate window math is
    # comparable across backbones.
    cam = np.asarray(cam, dtype=np.float32)
    if cam.shape != (IMAGE_SIZE, IMAGE_SIZE):
        import torch.nn.functional as F
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_t = F.interpolate(cam_t, size=(IMAGE_SIZE, IMAGE_SIZE),
                              mode="bilinear", align_corners=False)
        cam = cam_t.squeeze(0).squeeze(0).numpy()
    return cam


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _hierarchical_probs(
    *,
    lineage_logits: np.ndarray,
    subtype_logits: dict,
    flat_logits: np.ndarray | None,
    routing: str,
    flat_blend_weight: float,
):
    """Mirrors the soft-routing + flat-blend math in pipeline.lib.evaluation.metrics
    but operates on a single sample rather than a batch.

    Returns (lineage_probs (3,), subtype_probs_global (14,)).
    """
    lineage_probs = _softmax(lineage_logits)

    if routing == "soft":
        # P(global subtype j) = P(lineage k) * P(subtype j | lineage k)
        global_probs = np.zeros(NUM_SUBTYPES, dtype=np.float64)
        for lin_idx, start in enumerate(SUBTYPE_OFFSETS):
            head = subtype_logits[f"lineage_{lin_idx}"]
            head_probs = _softmax(head)
            k = head_probs.shape[0]
            global_probs[start:start + k] = lineage_probs[lin_idx] * head_probs
        if flat_logits is not None and flat_blend_weight > 0:
            blend = float(np.clip(flat_blend_weight, 0.0, 1.0))
            global_probs = (1 - blend) * global_probs + blend * _softmax(flat_logits)
    else:  # hard routing — pick the argmax lineage's subtype head
        lineage_pred = int(lineage_probs.argmax())
        head_probs = _softmax(subtype_logits[f"lineage_{lineage_pred}"])
        global_probs = np.zeros(NUM_SUBTYPES, dtype=np.float64)
        start = SUBTYPE_OFFSETS[lineage_pred]
        global_probs[start:start + head_probs.shape[0]] = head_probs

    # Numerical safety
    s = global_probs.sum()
    if s > 0:
        global_probs = global_probs / s
    return lineage_probs.astype(np.float64), global_probs
