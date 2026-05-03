from .mobilenet_hierarchy import HierarchicalMobileNetV2
from .resnet_hierarchy import HierarchicalResNet18
from .vit_hierarchy import HierarchicalViT
from .foundation_hierarchy import HierarchicalFoundationModel

MODEL_REGISTRY = {
    "vit": HierarchicalViT,
    "mobilenet": HierarchicalMobileNetV2,
    "resnet": HierarchicalResNet18,
}


def create_model(model_name: str, num_lineages: int, subtype_counts: list,
                 mlp_head: bool = False, spatial_dim: int = 0,
                 foundation_name: str = None, foundation_checkpoint=None,
                 foundation_freeze: bool = True):
    """Create a hierarchical model.

    For the standard ImageNet-pretrained backbones (vit/mobilenet/resnet),
    ignore the foundation_* arguments.

    For a pathology foundation model:
        model_name=="foundation"
        foundation_name in {"uni", "phikon"}  (see models.foundation_loader)
        foundation_checkpoint = path to weights
    """
    if model_name == "foundation":
        if foundation_name is None or foundation_checkpoint is None:
            raise ValueError("--model foundation requires --foundation-name and --foundation-checkpoint")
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
        )

    model_class = MODEL_REGISTRY.get(model_name)
    if model_class is None:
        raise ValueError(f"Unsupported model: {model_name}")
    return model_class(num_lineages=num_lineages, subtype_counts=subtype_counts,
                       mlp_head=mlp_head, spatial_dim=spatial_dim)
