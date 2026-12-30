"""Lazy model loading, caching, and metadata helpers for TerraScope."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src import DATA_DIR, MODELS_DIR
from src.architectures import build_model
from src.preprocessing import load_inference_config

MODEL_KEY_ALIASES: dict[str, str] = {
    "cnn": "custom_cnn",
    "custom_cnn": "custom_cnn",
    "custom cnn": "custom_cnn",
    "mobilenet": "mobilenetv2",
    "mobilenetv2": "mobilenetv2",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
}


def normalize_model_key(model_key: str) -> str:
    """Normalize user or API model identifiers to canonical keys."""
    key = model_key.strip().lower()
    if key not in MODEL_KEY_ALIASES:
        raise ValueError(
            f"Model '{model_key}' tidak dikenali. Gunakan 'mobilenetv2' atau 'custom_cnn'."
        )
    return MODEL_KEY_ALIASES[key]


def get_device() -> torch.device:
    """Select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names(path: Path | None = None) -> list[str]:
    """Load ordered class labels from models/class_names.json."""
    target = path or (MODELS_DIR / "class_names.json")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_class_mapping(path: Path | None = None) -> dict[str, int]:
    """Load class-to-index mapping from models/class_mapping.json."""
    target = path or (MODELS_DIR / "class_mapping.json")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_soil_information(path: Path | None = None) -> list[dict[str, Any]]:
    """Load agronomic profiles for all eight soil classes."""
    target = path or (DATA_DIR / "soil_information.json")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_soil_info_by_class(
    class_name: str,
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Look up agronomic information matching a dataset class label."""
    normalized = class_name.strip().lower()
    for item in load_soil_information(path):
        if item.get("class_name", "").strip().lower() == normalized:
            return item
    return None


def get_soil_info_by_slug(
    slug: str,
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Look up agronomic information matching a URL/file slug."""
    normalized = slug.strip().lower()
    for item in load_soil_information(path):
        if item.get("slug", "").strip().lower() == normalized:
            return item
    return None


class ModelManager:
    """Thread-safe lazy loader and cache for TerraScope PyTorch checkpoints."""

    def __init__(self, models_dir: Path | None = None, device: torch.device | None = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.device = device or get_device()
        self.config = load_inference_config(self.models_dir / "inference_config.json")
        self.class_names = load_class_names(self.models_dir / "class_names.json")
        self._models: dict[str, nn.Module] = {}
        self._lock = threading.Lock()

    def get_model_spec(self, model_key: str) -> dict[str, Any]:
        canonical = normalize_model_key(model_key)
        spec = self.config.get("models", {}).get(canonical)
        if not spec:
            raise KeyError(f"Konfigurasi model '{canonical}' tidak ditemukan.")
        return spec

    def get_model(self, model_key: str) -> nn.Module:
        canonical = normalize_model_key(model_key)
        if canonical in self._models:
            return self._models[canonical]

        with self._lock:
            if canonical in self._models:
                return self._models[canonical]

            spec = self.get_model_spec(canonical)
            checkpoint_path = self.models_dir / spec["filename"]
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"File model tidak ditemukan: {checkpoint_path}")

            dropout = float(spec.get("dropout", 0.3))
            model = build_model(
                canonical,
                num_classes=len(self.class_names),
                dropout=dropout,
            )
            state_dict = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self._models[canonical] = model
            return model

    def available_models(self) -> list[str]:
        available: list[str] = []
        for key, spec in self.config.get("models", {}).items():
            if (self.models_dir / spec["filename"]).exists():
                available.append(key)
        return available

    def get_display_name(self, model_key: str) -> str:
        return MODEL_DISPLAY_NAMES[normalize_model_key(model_key)]


_MANAGER: ModelManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_model_manager() -> ModelManager:
    """Return the process-wide cached ModelManager instance."""
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = ModelManager()
    return _MANAGER
