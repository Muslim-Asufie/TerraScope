"""Image loading and preprocessing aligned with models/inference_config.json."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from src import MODELS_DIR

DEFAULT_CONFIG_PATH = MODELS_DIR / "inference_config.json"


def load_inference_config(config_path: Path | None = None) -> dict[str, Any]:
    """Read inference configuration JSON from models/."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_image(source: str | Path | Image.Image | BinaryIO | bytes) -> Image.Image:
    """Load an image from a path, bytes, stream, or PIL Image in RGB mode."""
    if isinstance(source, Image.Image):
        image = source.copy()
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(BytesIO(source)) as opened:
            image = opened.copy()
    elif isinstance(source, (str, Path)):
        with Image.open(source) as opened:
            image = opened.copy()
    else:
        position = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        with Image.open(source) as opened:
            image = opened.copy()
        if position is not None and hasattr(source, "seek"):
            source.seek(position)

    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def get_eval_transform(config: dict[str, Any] | None = None) -> transforms.Compose:
    """Build deterministic resize and ImageNet normalization transform."""
    cfg = config or load_inference_config()
    size = tuple(cfg.get("resize", [224, 224]))
    norm = cfg.get("normalization", {})
    mean = norm.get("mean", [0.485, 0.456, 0.406])
    std = norm.get("std", [0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize((int(size[0]), int(size[1]))),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def preprocess_image(
    source: str | Path | Image.Image | BinaryIO | bytes,
    config: dict[str, Any] | None = None,
) -> tuple[Image.Image, torch.Tensor]:
    """Return the EXIF-corrected RGB PIL image and batched input tensor."""
    image = load_image(source)
    transform = get_eval_transform(config)
    tensor = transform(image).unsqueeze(0)
    return image, tensor


def resize_for_display(image: Image.Image, size: int = 224) -> Image.Image:
    """Resize a PIL image for Grad-CAM overlays and thumbnails."""
    return image.resize((size, size), Image.Resampling.BILINEAR)
