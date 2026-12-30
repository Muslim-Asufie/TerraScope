"""High-level inference helpers for single-model and side-by-side predictions."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn as nn
from PIL import Image

from src.gradcam import generate_gradcam
from src.model_loader import (
    get_model_manager,
    get_soil_info_by_class,
    normalize_model_key,
)
from src.preprocessing import load_image, preprocess_image


def predict_image(
    model: nn.Module,
    image_source: str | Path | Image.Image | BinaryIO | bytes,
    class_names: list[str],
    config: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run forward inference and return ranked class probabilities."""
    model.eval()
    target_device = device or next(model.parameters()).device
    _, input_tensor = preprocess_image(image_source, config=config)
    input_tensor = input_tensor.to(target_device)

    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(input_tensor)
        probs_tensor = torch.softmax(logits, dim=1).squeeze(0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    probs = probs_tensor.cpu().tolist()
    predicted_index = int(max(range(len(probs)), key=probs.__getitem__))
    confidence = float(probs[predicted_index])
    predicted_label = class_names[predicted_index]

    ranked = sorted(
        (
            {
                "index": idx,
                "label": class_names[idx],
                "probability": float(prob),
                "percentage": round(float(prob) * 100.0, 2),
            }
            for idx, prob in enumerate(probs)
        ),
        key=lambda item: item["probability"],
        reverse=True,
    )

    probability_map = {class_names[idx]: float(prob) for idx, prob in enumerate(probs)}

    return {
        "predicted_index": predicted_index,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "probabilities": ranked,
        "probability_map": probability_map,
        "top_k": ranked[:3],
        "inference_time_ms": round(elapsed_ms, 2),
    }


def _strip_pil_fields(gradcam_result: dict[str, Any], include_pil: bool) -> dict[str, Any]:
    if include_pil:
        return gradcam_result
    return {k: v for k, v in gradcam_result.items() if not k.endswith("_pil")}


def predict_with_model_key(
    model_key: str,
    image_source: str | Path | Image.Image | BinaryIO | bytes,
    include_gradcam: bool = False,
    include_pil: bool = False,
    validate_soil: bool = True,
    ood_sensitivity: str = "balanced",
) -> dict[str, Any]:
    """Predict soil class using a cached TerraScope model key."""
    from src.soil_validator import validate_soil_image

    manager = get_model_manager()
    canonical = normalize_model_key(model_key)
    image = load_image(image_source)

    validation: dict[str, Any] | None = None
    if validate_soil:
        validation = validate_soil_image(image, sensitivity=ood_sensitivity)
        if not validation["is_soil"]:
            return {
                "mode": "rejected",
                "is_soil": False,
                "validation": validation,
                "error": validation["message"],
            }

    model = manager.get_model(canonical)
    result = predict_image(
        model=model,
        image_source=image,
        class_names=manager.class_names,
        config=manager.config,
        device=manager.device,
    )
    result["model_key"] = canonical
    result["model_name"] = manager.get_display_name(canonical)
    result["soil_info"] = get_soil_info_by_class(result["predicted_label"])
    if validation is not None:
        result["is_soil"] = True
        result["validation"] = validation

    if include_gradcam:
        cam = generate_gradcam(
            model=model,
            model_key=canonical,
            image_source=image,
            class_names=manager.class_names,
            target_class=result["predicted_index"],
            config=manager.config,
            device=manager.device,
        )
        result["gradcam"] = _strip_pil_fields(cam, include_pil=include_pil)

    return result


def compare_models_on_image(
    image_source: str | Path | Image.Image | BinaryIO | bytes,
    include_gradcam: bool = False,
    include_pil: bool = False,
    validate_soil: bool = True,
    ood_sensitivity: str = "balanced",
) -> dict[str, Any]:
    """Run MobileNetV2 and Custom CNN on the same image and compare outputs."""
    from src.soil_validator import validate_soil_image

    image = load_image(image_source)
    validation: dict[str, Any] | None = None
    if validate_soil:
        validation = validate_soil_image(image, sensitivity=ood_sensitivity)
        if not validation["is_soil"]:
            return {
                "mode": "rejected",
                "is_soil": False,
                "validation": validation,
                "error": validation["message"],
            }

    mobilenet_result = predict_with_model_key(
        "mobilenetv2",
        image,
        include_gradcam=include_gradcam,
        include_pil=include_pil,
        validate_soil=False,
    )
    cnn_result = predict_with_model_key(
        "custom_cnn",
        image,
        include_gradcam=include_gradcam,
        include_pil=include_pil,
        validate_soil=False,
    )

    agree = mobilenet_result["predicted_label"] == cnn_result["predicted_label"]
    gap = round(abs(mobilenet_result["confidence_percent"] - cnn_result["confidence_percent"]), 2)

    response: dict[str, Any] = {
        "mode": "both",
        "primary_model": "mobilenetv2",
        "models_agree": agree,
        "confidence_gap_percent": gap,
        "recommendation": mobilenet_result,
        "results": {
            "mobilenetv2": mobilenet_result,
            "custom_cnn": cnn_result,
        },
    }
    if validation is not None:
        response["is_soil"] = True
        response["validation"] = validation
    return response
