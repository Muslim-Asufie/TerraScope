"""Tests for TerraScope model loading, Grad-CAM, and Flask API/pages."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app as flask_app
from src import SOIL_IMAGES_DIR
from src.architectures import CustomCNN, build_mobilenetv2, count_parameters
from src.gradcam import generate_gradcam
from src.model_loader import get_model_manager
from src.prediction import compare_models_on_image, predict_with_model_key
from src.preprocessing import preprocess_image

SAMPLE_IMAGE = SOIL_IMAGES_DIR / "red-soil.png"


def test_architectures_parameter_counts_and_output_shapes() -> None:
    import torch

    cnn = CustomCNN(num_classes=8, dropout=0.3)
    assert count_parameters(cnn) == 423304
    out_cnn = cnn(torch.zeros(1, 3, 224, 224))
    assert tuple(out_cnn.shape) == (1, 8)

    mobilenet = build_mobilenetv2(num_classes=8, dropout=0.3)
    assert count_parameters(mobilenet) == 2234120
    out_mob = mobilenet(torch.zeros(1, 3, 224, 224))
    assert tuple(out_mob.shape) == (1, 8)


def test_model_manager_loads_both_checkpoints() -> None:
    manager = get_model_manager()
    assert set(manager.available_models()) >= {"custom_cnn", "mobilenetv2"}
    assert len(manager.class_names) == 8

    mob = manager.get_model("mobilenetv2")
    cnn = manager.get_model("custom_cnn")
    assert mob is not None
    assert cnn is not None


def test_preprocess_real_specimen_image() -> None:
    assert SAMPLE_IMAGE.exists()
    image, tensor = preprocess_image(SAMPLE_IMAGE)
    assert image.mode == "RGB"
    assert tuple(tensor.shape) == (1, 3, 224, 224)


@pytest.mark.parametrize("model_key", ["mobilenetv2", "custom_cnn"])
def test_prediction_and_gradcam(model_key: str) -> None:
    manager = get_model_manager()
    result = predict_with_model_key(model_key, SAMPLE_IMAGE, include_gradcam=False)
    assert result["predicted_label"] in manager.class_names
    prob_sum = sum(item["probability"] for item in result["probabilities"])
    assert math.isclose(prob_sum, 1.0, abs_tol=1e-4)
    assert 0.0 <= result["confidence"] <= 1.0

    cam = generate_gradcam(
        model=manager.get_model(model_key),
        model_key=model_key,
        image_source=SAMPLE_IMAGE,
        class_names=manager.class_names,
        target_class=result["predicted_index"],
        config=manager.config,
        device=manager.device,
    )
    assert cam["overlay_pil"].size == (224, 224)
    assert cam["overlay_b64"].startswith("data:image/png;base64,")


def test_compare_models_on_image() -> None:
    payload = compare_models_on_image(SAMPLE_IMAGE, include_gradcam=True)
    assert payload["mode"] == "both"
    assert "mobilenetv2" in payload["results"]
    assert "custom_cnn" in payload["results"]
    assert "gradcam" in payload["results"]["mobilenetv2"]
    assert "gradcam" in payload["results"]["custom_cnn"]


def test_flask_pages_and_api() -> None:
    client = flask_app.test_client()

    for route in ["/", "/classification", "/comparison", "/encyclopedia", "/dashboard", "/about"]:
        response = client.get(route)
        assert response.status_code == 200, f"Route {route} returned {response.status_code}"

    clf_html = client.get("/classification").get_data(as_text=True)
    for marker in ("open-camera-btn", "camera-video", "capture-photo-btn", "camera-fallback-input"):
        assert marker in clf_html

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.get_json()["status"] == "ok"

    metrics_res = client.get("/api/metrics")
    assert metrics_res.status_code == 200
    metrics = metrics_res.get_json()
    assert len(metrics["mobilenet_report"]) == 8
    assert len(metrics["cnn_report"]) == 8

    soils_res = client.get("/api/soils?fertility=Tinggi")
    assert soils_res.status_code == 200
    assert soils_res.get_json()["count"] >= 1

    pred_res = client.post(
        "/api/predict",
        data={"sample_slug": "red-soil", "model": "mobilenetv2", "include_gradcam": "true"},
    )
    assert pred_res.status_code == 200
    pred_json = pred_res.get_json()
    assert pred_json["recommendation"]["gradcam"]["overlay_b64"].startswith("data:image/png;base64,")

    missing_res = client.post("/api/predict", data={"model": "mobilenetv2"})
    assert missing_res.status_code == 400

    bad_file_res = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not-an-image"), "note.txt"), "model": "mobilenetv2"},
        content_type="multipart/form-data",
    )
    assert bad_file_res.status_code == 400


def test_streamlit_helpers() -> None:
    from dashboard.streamlit_app import (
        LOGO_PATH,
        get_enriched_soils,
        image_to_data_uri,
        load_all_results,
    )

    bundle = load_all_results()
    assert len(bundle["conclusion_paragraphs"]) >= 1
    assert bundle["mob_cm"].shape == (8, 8)
    assert bundle["cnn_cm"].shape == (8, 8)

    assert {"label", "Total"}.issubset(bundle["class_dist"].columns)
    assert {"label", "Training", "Validation", "Testing"}.issubset(bundle["split_dist"].columns)
    assert {"label", "Before Augmentation", "After Augmentation"}.issubset(bundle["aug_dist"].columns)
    assert {"Training Accuracy", "Validation Accuracy", "Generalization Gap"}.issubset(
        bundle["overfitting"].columns
    )
    history_cols = {"epoch", "train_accuracy", "val_accuracy", "train_loss", "val_loss"}
    assert history_cols.issubset(bundle["mob_history"].columns)
    assert history_cols.issubset(bundle["cnn_history"].columns)

    soils = get_enriched_soils()
    assert len(soils) == 8
    for soil in soils:
        assert soil["f1_mobilenet"] > 0
        assert soil["sample_total"] > 0
        assert soil["image_uri"].startswith("data:image/")

    assert image_to_data_uri(str(LOGO_PATH)).startswith("data:image/svg+xml;base64,")


def test_soil_ood_validator_accepts_soil_and_rejects_non_soil() -> None:
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter

    from src import RESULTS_DIR
    from src.soil_validator import DEFAULT_OOD_STATS_PATH, validate_soil_image

    assert DEFAULT_OOD_STATS_PATH.exists()

    for img_path in sorted(SOIL_IMAGES_DIR.glob("*.png")):
        for mode in ("loose", "balanced", "strict"):
            res = validate_soil_image(img_path, sensitivity=mode)
            assert res["is_soil"] is True, (
                f"Real soil rejected ({mode}): {img_path.name} -> {res['reasons']}"
            )

    # Simulated real-world outdoor variation: slight blur + brightness shift.
    shifted = ImageEnhance.Brightness(
        Image.open(SOIL_IMAGES_DIR / "alluvial-soil.png").convert("RGB")
    ).enhance(1.18)
    shifted = shifted.filter(ImageFilter.GaussianBlur(radius=1.0))
    shifted_res = validate_soil_image(shifted, sensitivity="balanced")
    assert shifted_res["is_soil"] is True, f"Shifted soil rejected: {shifted_res['reasons']}"

    rng = np.random.default_rng(42)
    non_soil_inputs = [
        ("blank_white", Image.new("RGB", (224, 224), (255, 255, 255))),
        ("solid_blue", Image.new("RGB", (224, 224), (40, 110, 220))),
        ("bright_green", Image.new("RGB", (224, 224), (40, 180, 60))),
        ("random_noise", Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))),
        ("chart_perf", RESULTS_DIR / "comparison" / "performance_comparison.png"),
        ("chart_dist", RESULTS_DIR / "dataset" / "class_distribution.png"),
    ]
    for name, src in non_soil_inputs:
        res = validate_soil_image(src, sensitivity="balanced")
        assert res["is_soil"] is False, f"Non-soil accepted: {name} -> {res['metrics']}"

    rejected_pred = predict_with_model_key(
        "mobilenetv2",
        RESULTS_DIR / "comparison" / "performance_comparison.png",
        validate_soil=True,
    )
    assert rejected_pred["mode"] == "rejected"
    assert rejected_pred["is_soil"] is False

    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (40, 110, 220)).save(buf, format="PNG")
    buf.seek(0)
    client = flask_app.test_client()
    api_res = client.post(
        "/api/predict",
        data={
            "image": (buf, "sky.png"),
            "model": "mobilenetv2",
            "validate_soil": "true",
        },
        content_type="multipart/form-data",
    )
    assert api_res.status_code == 200
    body = api_res.get_json()
    assert body["mode"] == "rejected"
    assert body["is_soil"] is False
