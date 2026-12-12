import torch.nn as nn
from torchvision import models

SUPPORTED = ["efficientnet_b0", "efficientnet_v2_s", "convnext_tiny", "resnet50"]


def build_model(name, num_classes, pretrained=True):
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "efficientnet_v2_s":
        w = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_v2_s(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.convnext_tiny(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {SUPPORTED}")
    return m


def gradcam_layer(model, name):
    """Last convolutional block - used for Grad-CAM heat-maps."""
    if name.startswith("efficientnet") or name.startswith("convnext"):
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    raise ValueError(name)
