"""TerraScope: soil image classification and Grad-CAM explainability package."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
SOIL_IMAGES_DIR = PROJECT_ROOT / "static" / "images" / "soils"

__all__ = [
    "PROJECT_ROOT",
    "MODELS_DIR",
    "RESULTS_DIR",
    "DATA_DIR",
    "SOIL_IMAGES_DIR",
]
