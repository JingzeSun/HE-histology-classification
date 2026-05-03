import torch.nn as nn
from torchvision import models as tv_models


class FlatClassifier(nn.Module):
    SUPPORTED_BACKBONES = ("resnet", "vit", "mobilenet")

    def __init__(self, backbone: str, num_classes: int):
        super().__init__()
        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose from {self.SUPPORTED_BACKBONES}.")
        self.backbone_name = backbone
        if backbone == "resnet":
            net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self.head = nn.Linear(in_features, num_classes)
            self._forward_impl = self._forward_resnet
        elif backbone == "vit":
            net = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.IMAGENET1K_V1)
            in_features = net.hidden_dim
            net.heads = nn.Identity()
            self.backbone = net
            self.head = nn.Linear(in_features, num_classes)
            self._forward_impl = self._forward_vit
        else:  # mobilenet
            net = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1)
            in_features = net.classifier[1].in_features
            self.features = net.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(in_features, num_classes)
            self._forward_impl = self._forward_mobilenet

    def _forward_resnet(self, x):
        return self.head(self.backbone(x))

    def _forward_vit(self, x):
        return self.head(self.backbone(x))

    def _forward_mobilenet(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def forward(self, x):
        return {"logits": self._forward_impl(x)}


def create_flat_model(backbone: str, num_classes: int) -> FlatClassifier:
    """Mirrors pipeline/baseline/models.create_model: factory for the stagewise flat classifier."""
    return FlatClassifier(backbone, num_classes)
