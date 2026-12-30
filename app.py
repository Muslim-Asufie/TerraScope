"""TerraScope Flask web application and JSON inference API."""

from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from PIL import UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src import PROJECT_ROOT, RESULTS_DIR, SOIL_IMAGES_DIR
from src.model_loader import (
    get_model_manager,
    get_soil_info_by_slug,
    load_soil_information,
    normalize_model_key,
)
from src.prediction import compare_models_on_image, predict_with_model_key

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
STREAMLIT_URL = os.environ.get("TERRASCOPE_STREAMLIT_URL", "http://localhost:8501").rstrip("/")
STREAMLIT_HEALTH_URL = os.environ.get(
    "TERRASCOPE_STREAMLIT_HEALTH_URL", "http://127.0.0.1:8501/_stcore/health"
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: str | float | int | None, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None and value != "" else default
    except (TypeError, ValueError):
        return default


def _parse_classification_report(path: Path, class_names: list[str]) -> list[dict[str, Any]]:
    rows = _read_csv_rows(path)
    items: list[dict[str, Any]] = []
    class_set = set(class_names)
    for row in rows:
        label = row.get("", "").strip()
        if label in class_set:
            items.append(
                {
                    "label": label,
                    "precision": round(_to_float(row.get("precision")) * 100.0, 2),
                    "recall": round(_to_float(row.get("recall")) * 100.0, 2),
                    "f1": round(_to_float(row.get("f1-score")) * 100.0, 2),
                    "support": int(_to_float(row.get("support"))),
                }
            )
    return items


def _parse_confusion_matrix(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = list(csv.reader(handle))
    if not reader:
        return {"labels": [], "rows": [], "max_value": 1}
    labels = [col.strip() for col in reader[0][1:]]
    rows: list[dict[str, Any]] = []
    max_value = 1
    for line in reader[1:]:
        if not line:
            continue
        row_label = line[0].strip()
        values = [int(_to_float(cell)) for cell in line[1:]]
        if values:
            max_value = max(max_value, max(values))
        row_sum = sum(values) or 1
        cells = [
            {
                "value": val,
                "ratio": round(val / row_sum, 3),
                "is_diag": row_label == labels[idx] if idx < len(labels) else False,
            }
            for idx, val in enumerate(values)
        ]
        rows.append({"label": row_label, "values": values, "cells": cells, "total": row_sum})
    return {"labels": labels, "rows": rows, "max_value": max_value}


def _parse_history(path: Path) -> list[dict[str, Any]]:
    rows = _read_csv_rows(path)
    history: list[dict[str, Any]] = []
    for row in rows:
        history.append(
            {
                "epoch": int(_to_float(row.get("epoch"))),
                "train_loss": round(_to_float(row.get("train_loss")), 4),
                "train_accuracy": round(_to_float(row.get("train_accuracy")) * 100.0, 2),
                "val_loss": round(_to_float(row.get("val_loss")), 4),
                "val_accuracy": round(_to_float(row.get("val_accuracy")) * 100.0, 2),
                "learning_rate": _to_float(row.get("learning_rate")),
                "epoch_time": round(_to_float(row.get("epoch_time")), 2),
                "stage": row.get("stage", "").strip(),
            }
        )
    return history


def _read_conclusion_paragraphs(path: Path) -> list[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    cleaned: list[str] = []
    for block in blocks:
        if block.startswith("#"):
            continue
        single = " ".join(line.strip() for line in block.splitlines())
        single = single.replace("**", "")
        cleaned.append(single)
    return cleaned


@lru_cache(maxsize=1)
def load_experiment_data() -> dict[str, Any]:
    """Load real metrics, histories, reports, and dataset statistics from results/."""
    experiment = _read_json(RESULTS_DIR / "experiment_summary.json")
    dataset = _read_json(RESULTS_DIR / "dataset_summary.json")
    class_names = dataset["class_names"]

    cnn = experiment["custom_cnn"]
    mobilenet = experiment["mobilenetv2"]
    accuracy_gap = round((mobilenet["test_accuracy"] - cnn["test_accuracy"]) * 100.0, 2)
    f1_gap = round((mobilenet["f1_macro"] - cnn["f1_macro"]) * 100.0, 2)

    efficiency_rows = [
        {
            "model": row["model"],
            "train_minutes": round(_to_float(row["Training Time (Minutes)"]), 2),
            "inference_ms": round(_to_float(row["Inference Time (ms/image)"]), 2),
            "total_params": int(_to_float(row["Total Parameters"])),
            "model_size_mb": round(_to_float(row["Model Size (MB)"]), 2),
        }
        for row in _read_csv_rows(RESULTS_DIR / "comparison" / "computational_efficiency.csv")
    ]

    overfitting_rows = [
        {
            "model": row["model"],
            "train_acc": round(_to_float(row["Training Accuracy"]) * 100.0, 2),
            "val_acc": round(_to_float(row["Validation Accuracy"]) * 100.0, 2),
            "gap": round(_to_float(row["Generalization Gap"]) * 100.0, 2),
        }
        for row in _read_csv_rows(RESULTS_DIR / "comparison" / "overfitting_analysis.csv")
    ]

    class_dist_rows = [
        {
            "label": row["label"],
            "training": int(_to_float(row["Training"])),
            "testing": int(_to_float(row["Testing"])),
            "total": int(_to_float(row["Total"])),
            "percentage": round(_to_float(row["Percentage (%)"]), 2),
        }
        for row in _read_csv_rows(RESULTS_DIR / "dataset" / "class_distribution.csv")
    ]
    class_counts = {row["label"]: row for row in class_dist_rows}

    split_rows = [
        {
            "label": row["label"],
            "training": int(_to_float(row["Training"])),
            "validation": int(_to_float(row["Validation"])),
            "testing": int(_to_float(row["Testing"])),
            "total": int(_to_float(row["Total"])),
        }
        for row in _read_csv_rows(RESULTS_DIR / "dataset" / "split_distribution.csv")
    ]

    aug_rows = [
        {
            "label": row["label"],
            "before": int(_to_float(row["Before Augmentation"])),
            "after": int(_to_float(row["After Augmentation"])),
            "added": int(_to_float(row["Added Images"])),
        }
        for row in _read_csv_rows(RESULTS_DIR / "dataset" / "augmentation_distribution.csv")
    ]

    sample_pred_rows = [
        {
            "filename": row["Filename"],
            "actual": row["Actual"],
            "cnn_pred": row["CNN Prediction"],
            "cnn_conf": round(_to_float(row["CNN Confidence"]) * 100.0, 2),
            "cnn_correct": row["CNN Correct"].strip().lower() == "true",
            "mobilenet_pred": row["MobileNetV2 Prediction"],
            "mobilenet_conf": round(_to_float(row["MobileNetV2 Confidence"]) * 100.0, 2),
            "mobilenet_correct": row["MobileNetV2 Correct"].strip().lower() == "true",
        }
        for row in _read_csv_rows(RESULTS_DIR / "comparison" / "sample_predictions.csv")
    ]

    cnn_report = _parse_classification_report(
        RESULTS_DIR / "cnn" / "classification_report.csv", class_names
    )
    mobilenet_report = _parse_classification_report(
        RESULTS_DIR / "mobilenetv2" / "classification_report.csv", class_names
    )

    mobilenet_f1_map = {item["label"]: item["f1"] for item in mobilenet_report}

    return {
        "experiment": experiment,
        "dataset": dataset,
        "class_names": class_names,
        "cnn": cnn,
        "mobilenet": mobilenet,
        "accuracy_gap": accuracy_gap,
        "f1_gap": f1_gap,
        "efficiency": efficiency_rows,
        "overfitting": overfitting_rows,
        "class_distribution": class_dist_rows,
        "class_counts": class_counts,
        "split_distribution": split_rows,
        "augmentation_distribution": aug_rows,
        "sample_predictions": sample_pred_rows,
        "cnn_report": cnn_report,
        "mobilenet_report": mobilenet_report,
        "mobilenet_f1_map": mobilenet_f1_map,
        "cnn_confusion": _parse_confusion_matrix(RESULTS_DIR / "cnn" / "confusion_matrix.csv"),
        "mobilenet_confusion": _parse_confusion_matrix(
            RESULTS_DIR / "mobilenetv2" / "confusion_matrix.csv"
        ),
        "cnn_history": _parse_history(RESULTS_DIR / "cnn" / "training_history.csv"),
        "mobilenet_history": _parse_history(RESULTS_DIR / "mobilenetv2" / "training_history.csv"),
        "conclusion_paragraphs": _read_conclusion_paragraphs(RESULTS_DIR / "conclusion.md"),
    }


def _check_streamlit_running() -> bool:
    try:
        response = requests.get(STREAMLIT_HEALTH_URL, timeout=0.8)
        return response.status_code == 200
    except requests.RequestException:
        return False


def _enriched_soils() -> list[dict[str, Any]]:
    data = load_experiment_data()
    f1_map = data["mobilenet_f1_map"]
    counts = data["class_counts"]
    soils: list[dict[str, Any]] = []
    for item in load_soil_information():
        cls = item["class_name"]
        enriched = dict(item)
        enriched["f1_mobilenet"] = f1_map.get(cls, 0.0)
        enriched["sample_total"] = counts.get(cls, {}).get("total", 0)
        enriched["sample_train"] = counts.get(cls, {}).get("training", 0)
        enriched["sample_test"] = counts.get(cls, {}).get("testing", 0)
        soils.append(enriched)
    return soils


def _allowed_filename(filename: str) -> bool:
    if "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error: RequestEntityTooLarge):
    return jsonify({"error": "Ukuran berkas melebihi batas maksimum 10 MB."}), 400


@app.route("/")
def index():
    data = load_experiment_data()
    soils = _enriched_soils()
    return render_template(
        "index.html",
        active_page="home",
        data=data,
        soils=soils,
        featured_soil=soils[0],
    )


@app.route("/classification")
def classification():
    soils = _enriched_soils()
    return render_template(
        "classification.html",
        active_page="classification",
        soils=soils,
        default_model="mobilenetv2",
    )


@app.route("/comparison")
def comparison():
    data = load_experiment_data()
    figures = [
        {
            "title": "Perbandingan Metrik Evaluasi",
            "caption": "Accuracy, Precision, Recall, dan Macro F1-Score kedua model pada data uji.",
            "src": "/results-media/comparison/performance_comparison.png",
        },
        {
            "title": "Kurva Pelatihan Gabungan",
            "caption": "Perbandingan laju konvergensi validasi Custom CNN dan MobileNetV2.",
            "src": "/results-media/comparison/training_comparison.png",
        },
        {
            "title": "Efisiensi Komputasi",
            "caption": "Perbandingan waktu pelatihan, inferensi per citra, jumlah parameter, dan ukuran berkas.",
            "src": "/results-media/comparison/computational_efficiency.png",
        },
        {
            "title": "Confusion Matrix MobileNetV2",
            "caption": "Sebaran prediksi benar dan salah pada 1.462 citra uji (MobileNetV2).",
            "src": "/results-media/mobilenetv2/confusion_matrix.png",
        },
        {
            "title": "Confusion Matrix Custom CNN",
            "caption": "Sebaran prediksi benar dan salah pada 1.462 citra uji (Custom CNN).",
            "src": "/results-media/cnn/confusion_matrix.png",
        },
        {
            "title": "Perbandingan Visualisasi Grad-CAM",
            "caption": "Area fokus citra yang memengaruhi prediksi Custom CNN dan MobileNetV2.",
            "src": "/results-media/gradcam/gradcam_comparison.png",
        },
    ]
    return render_template(
        "comparison.html",
        active_page="comparison",
        data=data,
        figures=figures,
    )


@app.route("/encyclopedia")
def encyclopedia():
    soils = _enriched_soils()
    return render_template(
        "encyclopedia.html",
        active_page="encyclopedia",
        soils=soils,
    )


@app.route("/dashboard")
def dashboard():
    data = load_experiment_data()
    is_running = _check_streamlit_running()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        streamlit_url=STREAMLIT_URL,
        is_running=is_running,
        data=data,
    )


@app.route("/about")
def about():
    data = load_experiment_data()
    return render_template(
        "about.html",
        active_page="about",
        data=data,
    )


@app.route("/results-media/<path:filename>")
def results_media(filename: str):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        return jsonify({"error": "Format media tidak diizinkan."}), 404
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/health")
def health():
    manager = get_model_manager()
    return jsonify(
        {
            "status": "ok",
            "device": str(manager.device),
            "available_models": manager.available_models(),
        }
    )


@app.route("/api/dashboard-status")
def api_dashboard_status():
    return jsonify({"running": _check_streamlit_running(), "url": STREAMLIT_URL})


@app.route("/api/soils")
def api_soils():
    query = request.args.get("q", "").strip().lower()
    fertility = request.args.get("fertility", "").strip().lower()
    drainage = request.args.get("drainage", "").strip().lower()

    soils = _enriched_soils()
    filtered: list[dict[str, Any]] = []
    for item in soils:
        if fertility and item["fertility"].lower() != fertility:
            continue
        if drainage and item["drainage"].lower() != drainage:
            continue
        if query:
            haystack = " ".join(
                [
                    item["class_name"],
                    item["display_name"],
                    item["summary"],
                    " ".join(item["suitable_crops"]),
                ]
            ).lower()
            if query not in haystack:
                continue
        filtered.append(item)

    return jsonify({"count": len(filtered), "soils": filtered})


@app.route("/api/metrics")
def api_metrics():
    data = load_experiment_data()
    return jsonify(
        {
            "cnn": data["cnn"],
            "mobilenet": data["mobilenet"],
            "accuracy_gap": data["accuracy_gap"],
            "f1_gap": data["f1_gap"],
            "efficiency": data["efficiency"],
            "overfitting": data["overfitting"],
            "cnn_history": data["cnn_history"],
            "mobilenet_history": data["mobilenet_history"],
            "cnn_report": data["cnn_report"],
            "mobilenet_report": data["mobilenet_report"],
            "class_distribution": data["class_distribution"],
            "augmentation_distribution": data["augmentation_distribution"],
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    model_choice = (request.form.get("model") or "mobilenetv2").strip().lower()
    include_gradcam = (request.form.get("include_gradcam") or "false").strip().lower() in {
        "true",
        "1",
        "yes",
        "on",
    }
    validate_soil = (request.form.get("validate_soil") or "true").strip().lower() in {
        "true",
        "1",
        "yes",
        "on",
    }
    ood_sensitivity = (request.form.get("ood_sensitivity") or "balanced").strip().lower()
    sample_slug = (request.form.get("sample_slug") or "").strip().lower()

    image_source: Any = None
    source_name = ""

    uploaded = request.files.get("image")
    if uploaded and uploaded.filename:
        if not _allowed_filename(uploaded.filename):
            return (
                jsonify(
                    {
                        "error": (
                            "Format berkas tidak didukung. Gunakan PNG, JPG, JPEG, WEBP, atau BMP."
                        )
                    }
                ),
                400,
            )
        image_source = uploaded.read()
        if not image_source:
            return jsonify({"error": "Berkas citra kosong. Pilih berkas lain."}), 400
        source_name = uploaded.filename
    elif sample_slug:
        soil_info = get_soil_info_by_slug(sample_slug)
        if not soil_info:
            return jsonify({"error": f"Sampel tanah '{sample_slug}' tidak ditemukan."}), 400
        sample_path = (SOIL_IMAGES_DIR / f"{soil_info['slug']}.png").resolve()
        if SOIL_IMAGES_DIR.resolve() not in sample_path.parents or not sample_path.exists():
            return jsonify({"error": "Berkas sampel tanah tidak tersedia."}), 400
        image_source = sample_path
        source_name = f"{soil_info['display_name']} ({soil_info['class_name']})"
    else:
        return (
            jsonify(
                {"error": "Unggah foto tanah atau pilih salah satu sampel contoh terlebih dahulu."}
            ),
            400,
        )

    try:
        if model_choice == "both":
            payload = compare_models_on_image(
                image_source=image_source,
                include_gradcam=include_gradcam,
                include_pil=False,
                validate_soil=validate_soil,
                ood_sensitivity=ood_sensitivity,
            )
        else:
            canonical = normalize_model_key(model_choice)
            single = predict_with_model_key(
                model_key=canonical,
                image_source=image_source,
                include_gradcam=include_gradcam,
                include_pil=False,
                validate_soil=validate_soil,
                ood_sensitivity=ood_sensitivity,
            )
            if single.get("mode") == "rejected":
                payload = single
            else:
                payload = {
                    "mode": "single",
                    "primary_model": canonical,
                    "is_soil": single.get("is_soil", True),
                    "validation": single.get("validation"),
                    "recommendation": single,
                    "results": {canonical: single},
                }
        payload["source_name"] = source_name
        return jsonify(payload)
    except UnidentifiedImageError:
        return (
            jsonify(
                {
                    "error": (
                        "Berkas tidak dapat dibaca sebagai gambar. Pastikan file tidak rusak."
                    )
                }
            ),
            400,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception:
        app.logger.exception("Gagal menjalankan prediksi citra tanah.")
        return (
            jsonify({"error": "Terjadi gangguan saat memproses citra. Silakan coba lagi."}),
            500,
        )


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
