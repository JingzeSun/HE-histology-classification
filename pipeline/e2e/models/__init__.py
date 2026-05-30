from .mobilenet_hierarchy import HierarchicalMobileNetV2
from .pixel_hierarchy import HierarchicalPixelClassifier
from .resnet_hierarchy import HierarchicalResNet18
from .vit_hierarchy import HierarchicalViT
from .foundation_hierarchy import HierarchicalFoundationModel

MODEL_REGISTRY = {
    "vit": HierarchicalViT,
    "mobilenet": HierarchicalMobileNetV2,
    "resnet": HierarchicalResNet18,
    "pixel": HierarchicalPixelClassifier,
}


def create_model(model_name: str, num_lineages: int, subtype_counts: list,
                 mlp_head: bool = False, spatial_dim: int = 0,
                 foundation_name: str = None, foundation_checkpoint=None,
                 foundation_freeze: bool = True,
                 head_style: str = "linear", projection_depth: int = 1,
                 subtype_ood_class: bool = False, spatial_late_dim: int = 0,
                 lineage_adapter_dim: int = 0,
                 image_size: int = 224, pixel_pool_size: int = 0):
    """Create a hierarchical model.

    For the standard ImageNet-pretrained backbones (vit/mobilenet/resnet),
    ignore the foundation_* arguments.

    For a pathology foundation model:
        model_name=="foundation"
        foundation_name in {"uni", "phikon"}  (see models.foundation_loader)
        foundation_checkpoint = path to weights

    Step 4 / 3 / 5 extra knobs (kept default-OFF for backward-compatible v6 behavior):
        head_style:        "linear" (legacy, default) or "mlp" for lineage/flat/aux heads
        projection_depth:  1 (legacy) or 2 for the shared projection MLP
        subtype_ood_class: if True, each subtype head outputs K+1 (extra "OOD" class)
        spatial_late_dim:  >0 enables the spatial-only late-fusion head (Step 5)
    """
    extra_kwargs = {
        "head_style": head_style,
        "projection_depth": projection_depth,
        "subtype_ood_class": subtype_ood_class,
        "spatial_late_dim": spatial_late_dim,
        "lineage_adapter_dim": lineage_adapter_dim,
    }
    if model_name == "foundation":
        if foundation_name is None:
            raise ValueError("--model foundation requires --foundation-name")
        # foundation_checkpoint=None is allowed (skeleton-only build); the
        # caller is then responsible for loading a downstream-trained
        # state_dict that overwrites the random backbone init. See app/
        # core/model_loader.py for the inference path that uses this.
        from .foundation_loader import load_foundation_encoder
        encoder, feature_dim = load_foundation_encoder(foundation_name, foundation_checkpoint)
        return HierarchicalFoundationModel(
            encoder=encoder,
            feature_dim=feature_dim,
            num_lineages=num_lineages,
            subtype_counts=subtype_counts,
            mlp_head=mlp_head,
            spatial_dim=spatial_dim,
            freeze_backbone=foundation_freeze,
            **extra_kwargs,
        )

    model_class = MODEL_REGISTRY.get(model_name)
    if model_class is None:
        raise ValueError(f"Unsupported model: {model_name}")
    if model_name == "vit":
        return model_class(num_lineages=num_lineages, subtype_counts=subtype_counts,
                           mlp_head=mlp_head, spatial_dim=spatial_dim, **extra_kwargs)
    if model_name == "pixel":
        return model_class(num_lineages=num_lineages, subtype_counts=subtype_counts,
                           mlp_head=mlp_head, spatial_dim=spatial_dim,
                           pool_size=pixel_pool_size, image_size=image_size)
    # resnet / mobilenet do not yet implement the new knobs; fall back to legacy signature.
    return model_class(num_lineages=num_lineages, subtype_counts=subtype_counts,
                       mlp_head=mlp_head, spatial_dim=spatial_dim)
