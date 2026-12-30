"""Pure-PyTorch Grad-CAM generation for CustomCNN and MobileNetV2."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.model_loader import normalize_model_key
from src.preprocessing import preprocess_image, resize_for_display


def get_target_layer(model: nn.Module, model_key: str) -> nn.Module:
    """Return the last spatial Conv2d layer before pooling.

    Hooking the Conv2d layer (rather than an inplace ReLU/ReLU6) prevents
    PyTorch autograd backward-hook version conflicts.
    """
    canonical = normalize_model_key(model_key)
    if canonical == "custom_cnn":
        # features[12] is Conv2d(128, 256, kernel_size=3, padding=1), followed by BatchNorm2d.
        return model.features[12]
    # features[-1][0] is Conv2d(320, 1280, kernel_size=1), followed by BatchNorm2d.
    return model.features[-1][0]


def pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image as a data-URI PNG string."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _colorize_cam(cam_2d: np.ndarray) -> np.ndarray:
    cmap = matplotlib.colormaps["jet"]
    rgba = cmap(np.clip(cam_2d, 0.0, 1.0))
    return (rgba[:, :, :3] * 255.0).astype(np.uint8)


def generate_gradcam(
    model: nn.Module,
    model_key: str,
    image_source: str | Path | Image.Image | BinaryIO | bytes,
    class_names: list[str],
    target_class: int | None = None,
    config: dict[str, Any] | None = None,
    device: torch.device | None = None,
    alpha: float = 0.45,
) -> dict[str, Any]:
    """Compute Grad-CAM heatmap and overlay for a single soil image."""
    model.eval()
    target_device = device or next(model.parameters()).device
    cfg_size = int((config or {}).get("image_size", 224))

    original_image, input_tensor = preprocess_image(image_source, config=config)
    input_tensor = input_tensor.to(target_device)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = get_target_layer(model, model_key)

    def forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        activations.append(output.detach())
        output.register_hook(lambda grad: gradients.append(grad.detach()))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            if target_class is None:
                target_idx = int(logits.argmax(dim=1).item())
            else:
                target_idx = int(target_class)
            score = logits[0, target_idx]
            score.backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM gagal menangkap aktivasi atau gradien dari target layer.")

    act = activations[0]  # (1, C, H, W)
    grad = gradients[0]  # (1, C, H, W)
    weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
    cam = torch.sum(weights * act, dim=1, keepdim=True)  # (1, 1, H, W)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(cfg_size, cfg_size), mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()

    cam_min = float(cam_np.min())
    cam_max = float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_np, dtype=np.float32)

    original_resized = resize_for_display(original_image, size=cfg_size)
    rgb_uint8 = np.array(original_resized, dtype=np.uint8)
    heatmap_uint8 = _colorize_cam(cam_norm)

    overlay_float = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * heatmap_uint8.astype(
        np.float32
    )
    overlay_uint8 = np.clip(overlay_float, 0, 255).astype(np.uint8)

    heatmap_pil = Image.fromarray(heatmap_uint8, mode="RGB")
    overlay_pil = Image.fromarray(overlay_uint8, mode="RGB")

    return {
        "original_pil": original_resized,
        "heatmap_pil": heatmap_pil,
        "overlay_pil": overlay_pil,
        "original_b64": pil_to_base64_png(original_resized),
        "heatmap_b64": pil_to_base64_png(heatmap_pil),
        "overlay_b64": pil_to_base64_png(overlay_pil),
        "target_class": target_idx,
        "target_label": class_names[target_idx],
    }
