from .vit_flat import FlatViT
from .resnet_flat import FlatResNet18

MODEL_REGISTRY = {
    "vit": FlatViT,
    "resnet": FlatResNet18,
}


def create_flat_model(model_name: str, num_classes: int, mlp_head: bool = False,
                      spatial_dim: int = 0):
    cls = MODEL_REGISTRY.get(model_name)
    if cls is None:
        raise ValueError(f"Unsupported flat model: {model_name}. Choose from {sorted(MODEL_REGISTRY)}.")
    return cls(num_classes=num_classes, mlp_head=mlp_head, spatial_dim=spatial_dim)
