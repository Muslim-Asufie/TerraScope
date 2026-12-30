"""Model architectures matching the TerraScope training notebook."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """Four-block convolutional network trained from scratch on Soil Data V3."""

    def __init__(self, num_classes: int = 8, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Convolution Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            # Convolution Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            # Convolution Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            # Convolution Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pooling(x)
        return self.classifier(x)


def build_mobilenetv2(num_classes: int = 8, dropout: float = 0.3) -> nn.Module:
    """MobileNetV2 backbone with a dropout-linear classification head."""
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes),
    )
    return model


def build_model(model_key: str, num_classes: int = 8, dropout: float = 0.3) -> nn.Module:
    """Instantiate a supported TerraScope architecture by key."""
    key = model_key.strip().lower()
    if key in {"custom_cnn", "cnn"}:
        return CustomCNN(num_classes=num_classes, dropout=dropout)
    if key in {"mobilenetv2", "mobilenet"}:
        return build_mobilenetv2(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unsupported model key: {model_key!r}")


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters())
