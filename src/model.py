from __future__ import annotations

from typing import List

import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = (
    "resnet18",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "densenet121",
)


def _disable_inplace_activations(module: nn.Module) -> None:
    """Disable inplace activations so Grad-CAM backward hooks never fail."""
    for m in module.modules():
        if hasattr(m, "inplace"):
            m.inplace = False


def build_model(
    backbone: str,
    num_classes: int = 8,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Build an ImageNet-pretrained transfer learning model for blood cell classification."""
    backbone = backbone.lower()
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}.")

    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif backbone == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout)
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif backbone == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    _disable_inplace_activations(model)
    return model


def get_classifier_modules(model: nn.Module, backbone: str) -> List[nn.Module]:
    """Return the final classification module(s) for a supported backbone."""
    backbone = backbone.lower()
    if backbone == "resnet18":
        return [model.fc]
    if backbone in ("mobilenet_v3_large", "efficientnet_b0", "densenet121"):
        return [model.classifier]
    raise ValueError(f"Unsupported backbone '{backbone}'.")


def set_backbone_trainable(model: nn.Module, backbone: str, mode: str = "full") -> None:
    """Configure layer trainability: 'frozen' (head only), 'top_blocks' (last blocks + head), or 'full'."""
    backbone = backbone.lower()
    mode = mode.lower()

    if mode == "full":
        for param in model.parameters():
            param.requires_grad = True
        return

    for param in model.parameters():
        param.requires_grad = False

    if mode == "top_blocks":
        if backbone == "resnet18":
            for param in model.layer4.parameters():
                param.requires_grad = True
        elif backbone in ("mobilenet_v3_large", "efficientnet_b0"):
            for param in model.features[-2:].parameters():
                param.requires_grad = True
        elif backbone == "densenet121":
            for param in model.features.denseblock4.parameters():
                param.requires_grad = True
            for param in model.features.norm5.parameters():
                param.requires_grad = True
    elif mode != "frozen":
        raise ValueError(f"Unsupported trainability mode '{mode}'. Use 'frozen', 'top_blocks', or 'full'.")

    for head in get_classifier_modules(model, backbone):
        for param in head.parameters():
            param.requires_grad = True


def get_gradcam_target_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM visualization."""
    backbone = backbone.lower()
    if backbone == "resnet18":
        return model.layer4[-1]
    if backbone in ("mobilenet_v3_large", "efficientnet_b0"):
        return model.features[-1]
    if backbone == "densenet121":
        return model.features.denseblock4
    raise ValueError(f"Unsupported backbone '{backbone}'.")
