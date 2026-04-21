from .mobilenet_hierarchy import HierarchicalMobileNetV2
from .resnet_hierarchy import HierarchicalResNet18
from .vit_hierarchy import HierarchicalViT

MODEL_REGISTRY = {
    "vit": HierarchicalViT,
    "mobilenet": HierarchicalMobileNetV2,
    "resnet": HierarchicalResNet18,
}


def create_model(model_name: str, num_lineages: int, subtype_counts: list, mlp_head: bool = False):
    model_class = MODEL_REGISTRY.get(model_name)
    if model_class is None:
        raise ValueError(f"Unsupported model: {model_name}")
    return model_class(num_lineages=num_lineages, subtype_counts=subtype_counts, mlp_head=mlp_head)
