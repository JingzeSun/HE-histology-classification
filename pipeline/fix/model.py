"""Fix-model architectures.

A fix model is a small image classifier with N output classes (where N is
the size of the fix's discriminator class set, typically 3-6). The
backbone is the same family as the main model (ViT-B/16 or ResNet18) so
the H&E feature extraction is consistent. Only the head and the number
of output classes differ.

We deliberately do NOT include spatial / shape feature inputs here — keep
the cascade simple: image in, refined class out.
"""
from torch import nn
import torchvision.models as models


def _make_head(in_dim: int, num_classes: int, mlp: bool = False) -> nn.Module:
    if not mlp:
        return nn.Linear(in_dim, num_classes)
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )


class FixViT(nn.Module):
    def __init__(self, num_classes: int, mlp_head: bool = False):
        super().__init__()
        backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.hidden_dim
        backbone.heads = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.classifier = _make_head(hidden_dim, num_classes, mlp=mlp_head)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return self.classifier(feat)


class FixResNet18(nn.Module):
    def __init__(self, num_classes: int, mlp_head: bool = False):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        hidden_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = _make_head(hidden_dim, num_classes, mlp=mlp_head)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return self.classifier(feat)


def create_fix_model(backbone: str, num_classes: int, mlp_head: bool = False) -> nn.Module:
    if backbone == "vit":
        return FixViT(num_classes=num_classes, mlp_head=mlp_head)
    if backbone == "resnet":
        return FixResNet18(num_classes=num_classes, mlp_head=mlp_head)
    raise ValueError(f"Unsupported fix backbone: {backbone}")
