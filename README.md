# TerraScope
### Deep Learning-Based Soil Type Classification with Grad-CAM Explainability

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://terrascope-ml.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-1B3B2B?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-1B3B2B?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Soil%20Data%20V3-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/gosegomenwe/soil-data-v3)
[![License: MIT](https://img.shields.io/badge/License-MIT-8A4B1E.svg)](pyproject.toml)

<div align="center">
  <img src="https://img.shields.io/badge/Test%20Accuracy-95.14%25-1B3B2B" alt="Best test accuracy">
  <img src="https://img.shields.io/badge/Models-2-244B37" alt="Two models">
  <img src="https://img.shields.io/badge/Classes-8-8A4B1E" alt="8 classes">
  <img src="https://img.shields.io/badge/Final%20Dataset-6%2C006%20Images-1B3B2B" alt="6,006 final images">
</div>

<div align="center">
  <h3>Read the ground from a single surface photograph.</h3>
  <p>Classify · Explain · Cultivate</p>
</div>

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Models Architecture](#models-architecture)
- [Performance Comparison](#performance-comparison)
- [Detailed Per-Class Performance](#detailed-per-class-performance)
- [Error Analysis](#error-analysis)
- [Comprehensive Model Comparison](#comprehensive-model-comparison)
- [Key Features](#key-features)
- [Installation](#installation)
- [Usage](#usage)
- [Live Demo](#live-demo)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)
- [References](#references)
- [Contributors](#contributors)
- [License](#license)
- [Acknowledgments](#acknowledgments)
- [Contact](#contact)
- [Quick Stats](#quick-stats)

---

## Overview

**TerraScope** is a web application for identifying eight soil types from digital surface photographs using deep learning. It compares a baseline **Custom CNN** trained from scratch with a transfer-learning **MobileNetV2** trained in two stages (feature extraction and fine-tuning), supported by **Grad-CAM** visual explanations, an **out-of-distribution (OOD) soil validator**, and an Indonesian agronomic reference guide.

The application ships as a standalone six-page **Streamlit** web interface ready for Streamlit Community Cloud (`dashboard/streamlit_app.py`) alongside an optional **Flask** web server and JSON API (`app.py`) for local or WSGI deployment.

### Academic Context

- **Developer:** Muslim Asufie
- **Student ID (NIM):** `202510370110124`
- **Course:** Machine Learning (Pembelajaran Mesin)
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Agriculture / Soil Analysis
- **Data Type:** Image

### Project Highlights

- Two PyTorch architectures: Custom CNN (baseline) and MobileNetV2 (two-stage transfer learning).
- Deduplicated and class-balanced Soil Data V3 dataset across 8 soil classes (6,006 final images after offline augmentation).
- Best held-out testing accuracy of **95.14%** and macro F1-score of **95.01%** (MobileNetV2).
- Pure-PyTorch Grad-CAM heatmap and overlay visualizations highlighting image regions behind each prediction.
- Two-tier OOD soil validator calibrated on 1,144 soil embeddings to reject clearly non-soil inputs (charts, solid colors, random noise, heavily saturated sky or foliage).
- Standalone six-page Streamlit interface (Beranda, Klasifikasi, Perbandingan, Ensiklopedia, Dataset, Tentang) styled in a Botanical Field Atlas palette (Forest Green `#1B3B2B`, Ivory `#FAF7F0`, Sand Beige `#EAE0CC`, Earth Terracotta `#8A4B1E`).

> TerraScope is an educational prototype for image-based soil classification. Soil texture, pH, and fertility assessments should be verified with laboratory or field testing before large-scale agricultural decisions.

---

## Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Soil Data V3 |
| Source | [Kaggle: Soil Data V3](https://www.kaggle.com/datasets/gosegomenwe/soil-data-v3) |
| Original Total Images | 5,251 (3,667 training, 1,584 testing) |
| Corrupted Images | 0 |
| Duplicate Images Removed (SHA-256) | 952 |
| Clean Total Images | 4,299 (2,837 train+val, 1,462 held-out test) |
| Offline Augmented Images Added | 1,707 |
| Final Total Images | 6,006 |
| Classes | 8 |
| Average Clean Image Resolution | 502.58 × 396.19 pixels |
| Model Input Dimensions | 224 × 224 × 3 (RGB) |
| Imbalance Ratio (Before -> After Aug) | 2.13 -> 1.00 |

The eight classes are `Alluvial soil`, `Black`, `Chalky`, `Clay soil`, `Mary`, `Red soil`, `Sand`, and `Silt`. Note: the dataset label `Mary` refers to marl (napal) soil.

### Class Distribution and Split

The held-out test split (`1,462` images) and validation split (`568` images) contain only clean, unaugmented photographs. Offline augmentation balances the training split to `497` images per class (`3,976` final training images).

| Class | Train (Original) | Aug Added | Train (Final) | Validation | Testing (Held-Out) | Clean Total |
|---|---:|---:|---:|---:|---:|---:|
| Alluvial soil | 403 | 94 | 497 | 101 | 287 | 791 |
| Black | 230 | 267 | 497 | 57 | 182 | 469 |
| Chalky | 287 | 210 | 497 | 72 | 161 | 520 |
| Clay soil | 189 | 308 | 497 | 47 | 142 | 378 |
| Mary | 309 | 188 | 497 | 78 | 170 | 557 |
| Red soil | 262 | 235 | 497 | 66 | 196 | 524 |
| Sand | 296 | 201 | 497 | 74 | 168 | 538 |
| Silt | 293 | 204 | 497 | 73 | 156 | 522 |
| **Total (8 classes)** | **2,269** | **1,707** | **3,976** | **568** | **1,462** | **4,299** |

### Data Distribution Visualization

```text
Training (Final)  66.2%  █████████████████████████████████  3,976
Validation         9.5%  █████                                568
Testing           24.3%  ████████████                       1,462
```

![Clean Class Distribution](results/dataset/class_distribution.png)

![Offline Augmentation Comparison](results/dataset/augmentation_comparison.png)

Raw dataset files are excluded from Git via `.gitignore` (`dataset/`). One representative specimen image per class is bundled inside `static/images/soils/` so users can test inference immediately.

---

## Data Preprocessing

Both models share the exact same split manifests, random seed (`42`), class ordering (`models/class_names.json`), and evaluation transform (`models/inference_config.json`).

```text
Soil Data V3 (5,251 images)
    ↓
SHA-256 Deduplication & Integrity Check (952 duplicates removed, 0 corrupted)
    ↓
Train / Validation Split (2,269 / 568) + Held-Out Test Set (1,462)
    ↓
Offline Augmentation to Balance Training Set (497 images/class -> 3,976)
    ↓
EXIF Transpose, RGB Conversion, Resize (224 × 224)
    ↓
Online Training Augmentation (train only) & ImageNet Normalization
    ↓
Training / Validation / Held-Out Testing
```

### Preprocessing Configuration

| Stage | Setting |
|---|---|
| EXIF Correction | `ImageOps.exif_transpose` |
| Color Mode | RGB (3 channels) |
| Resize | `224 × 224` pixels |
| Normalization Mean | `[0.485, 0.456, 0.406]` |
| Normalization Std | `[0.229, 0.224, 0.225]` |
| Online Train Augment | `RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1))`, horizontal/vertical flip (`p=0.5`), rotation (`15°`), mild `ColorJitter` |
| Evaluation Transform | `Resize((224, 224))` -> `ToTensor()` -> `Normalize` |
| Global Seed | `42` |

Split manifests are saved under `results/dataset/` (`train_manifest.csv`, `validation_manifest.csv`, `test_manifest.csv`).

---

## Models Architecture

### 1. Custom CNN (Baseline)

A four-block convolutional network trained from scratch without pretrained weights (`src/architectures.py`).

```text
Input (224 × 224 × 3)
    ↓
Conv2d(3, 32, k=3, p=1) → BatchNorm2d → ReLU → MaxPool2d(2)
    ↓
Conv2d(32, 64, k=3, p=1) → BatchNorm2d → ReLU → MaxPool2d(2)
    ↓
Conv2d(64, 128, k=3, p=1) → BatchNorm2d → ReLU → MaxPool2d(2)
    ↓
Conv2d(128, 256, k=3, p=1) → BatchNorm2d → ReLU → MaxPool2d(2)
    ↓
AdaptiveAvgPool2d((1, 1)) → Flatten
    ↓
Dropout(0.3) → Linear(256, 128) → ReLU → Dropout(0.3) → Linear(128, 8)
```

- **Total Parameters:** `423,304`
- **Saved Checkpoint Size:** `1.63 MB` (`models/cnn_model.pth`)
- **Optimizer:** `AdamW` (batch size `32`, max epochs `30`, early stopping patience `5`)
- **Completed / Best Epoch:** `30` completed, best at epoch `29`
- **Grad-CAM Target Layer:** `model.features[12]` (final `Conv2d(128, 256)`)

### 2. MobileNetV2 (Selected Default Model)

An ImageNet-pretrained MobileNetV2 backbone using inverted residual blocks and depthwise separable convolutions, with a custom classification head trained in two stages: **Feature Extraction** followed by **Fine-Tuning**.

```text
Input (224 × 224 × 3)
    ↓
MobileNetV2 Backbone (ImageNet pretrained)
    ↓
AdaptiveAvgPool2d((1, 1)) → 1,280 features
    ↓
Dropout(0.3) → Linear(1,280, 8)
```

- **Total Parameters:** `2,234,120`
- **Saved Checkpoint Size:** `8.76 MB` (`models/mobilenetv2_model.pth`)
- **Selected Stage:** Fine-Tuning (chosen by lowest validation loss)
- **Optimizer:** `AdamW` (batch size `32`, max epochs `30`, early stopping patience `5`)
- **Completed / Best Epoch:** `23` completed, best at epoch `18`
- **Grad-CAM Target Layer:** `model.features[-1][0]` (final `Conv2d(320, 1280)`)

**Training Notebook:** [`notebooks/Model_TerraScope.ipynb`](notebooks/Model_TerraScope.ipynb)

---

## Performance Comparison

### Overall Model Performance

Measured on the same held-out test split of `1,462` clean images. Precision, recall, and F1-score use macro averaging across all 8 classes.

| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Val Accuracy | Val Loss |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 77.77% | 77.19% | 76.80% | 76.20% | 77.99% | 0.5772 |
| **MobileNetV2** | **95.14%** | **95.08%** | **95.04%** | **95.01%** | **96.65%** | **0.1052** |

### Performance Visualization

![Model Performance Comparison](results/comparison/performance_comparison.png)

```text
MobileNetV2   ██████████████████████████████████████    95.14%
Custom CNN    ███████████████████████████████           77.77%
```

### Computational Efficiency

| Model | Training Time (min) | Batched Inference (ms/image) | Total Parameters | Saved Model Size (MB) |
|---|---:|---:|---:|---:|
| Custom CNN | 29.26 | **0.82** | **423,304** | **1.63** |
| **MobileNetV2** | **27.08** | 1.20 | 2,234,120 | 8.76 |

![Computational Efficiency Comparison](results/comparison/computational_efficiency.png)

### Training Accuracy and Loss Curves

<details open>
<summary><strong>MobileNetV2 (Feature Extraction &amp; Fine-Tuning)</strong></summary>

![MobileNetV2 Training History](results/mobilenetv2/training_history.png)

</details>

<details>
<summary><strong>Custom CNN (Baseline)</strong></summary>

![Custom CNN Training History](results/cnn/training_history.png)

</details>

**Complete results:** [`model_comparison.csv`](results/comparison/model_comparison.csv) · [`experiment_summary.json`](results/experiment_summary.json) · [`conclusion.md`](results/conclusion.md)

---

## Detailed Per-Class Performance

F1-scores and test support from [`results/mobilenetv2/classification_report.csv`](results/mobilenetv2/classification_report.csv) and [`results/cnn/classification_report.csv`](results/cnn/classification_report.csv).

| Soil Class | Test Support | MobileNetV2 F1 | Custom CNN F1 | Gain (pp) |
|---|---:|---:|---:|---:|
| Alluvial soil | 287 | 95.30% | 87.27% | +8.03 |
| Black | 182 | 95.37% | 79.67% | +15.70 |
| Chalky | 161 | 92.17% | 72.91% | +19.26 |
| Clay soil | 142 | 93.38% | 78.60% | +14.78 |
| Mary | 170 | 96.53% | 68.75% | +27.78 |
| Red soil | 196 | **98.71%** | 97.72% | +0.99 |
| Sand | 168 | 92.21% | 51.64% | **+40.57** |
| Silt | 156 | 96.44% | 73.04% | +23.40 |

The largest improvement occurs on **Sand** (`+40.57 pp`) and **Mary** (`+27.78 pp`), which the baseline Custom CNN frequently confused with each other.

---

## Error Analysis

Calculated directly from the confusion matrices on the `1,462`-image held-out test set.

| Model | Correct Predictions | Incorrect Predictions | Generalization Gap (Train - Val Acc) |
|---|---:|---:|---:|
| Custom CNN | 1,137 | 325 | -1.21 pp |
| **MobileNetV2** | **1,391** | **71** | **+0.96 pp** |

### MobileNetV2 Confusion Matrix (Best Overall Model)

![MobileNetV2 Confusion Matrix](results/mobilenetv2/confusion_matrix.png)

### Custom CNN Confusion Matrix

![Custom CNN Confusion Matrix](results/cnn/confusion_matrix.png)

### Explainable AI (Grad-CAM Comparison)

![Grad-CAM Comparison](results/gradcam/gradcam_comparison.png)

Grad-CAM overlays verify that predictions focus on soil grain textures and surface coloration rather than corners or flat borders.

### Evaluation Limitations

- Visual classification depends heavily on lighting, white balance, camera distance, and background clutter.
- The OOD soil validator reduces false predictions on clearly non-soil images without retraining, but it is not a replacement for a dedicated binary `Soil vs Non-Soil` gatekeeper trained on diverse real-world non-soil photographs.
- Softmax probabilities represent relative class affinity among the 8 trained labels, not calibrated real-world probability.

---

## Comprehensive Model Comparison

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Custom CNN** | Smallest checkpoint (`1.63 MB`); fastest batched inference (`0.82 ms/image`); no pretrained weights | Lower accuracy (`77.77%`), struggles on `Sand` (`51.64%` F1) and `Mary` (`68.75%` F1) | Lightweight baseline and side-by-side comparison |
| **MobileNetV2** | Highest accuracy (`95.14%`), macro F1 (`95.01%`), lowest val loss (`0.1052`), small generalization gap (`+0.96 pp`) | Larger checkpoint (`8.76 MB`) and slightly slower batch inference (`1.20 ms/image`) | Default model for TerraScope web inference |

### Model Selection

- **Default model:** MobileNetV2 (Fine-Tuning), selected by lowest validation loss (`0.1052`).
- **Accuracy margin:** `+17.37` percentage points above Custom CNN (`+18.81 pp` on macro F1).
- **Stored selection metadata:** [`results/comparison/best_model.json`](results/comparison/best_model.json).

---

## Key Features

The standalone Streamlit application (`dashboard/streamlit_app.py`) uses a custom **Botanical Field Atlas** theme (Forest Green `#1B3B2B`, Ivory `#FAF7F0`, Sand Beige `#EAE0CC`, Earth Terracotta `#8A4B1E`) organized into six pages accessible from a top navigation bar:

### Beranda (Home)
- Asymmetric editorial hero with an interactive 8-soil specimen preview plate.
- Real experiment metrics ledger, 4-stage pipeline summary, Grad-CAM spotlight, and quick-test links for all 8 soil classes.

### Klasifikasi (Classification Studio)
- Choose any of the 8 built-in dataset specimens or upload a PNG, JPG, JPEG, WEBP, or BMP image (max 10 MB).
- Run **MobileNetV2 (Utama)**, **Custom CNN**, or **Bandingkan Keduanya** side-by-side.
- View ranked probabilities (Plotly), multi-tab Grad-CAM views (`Semua`, `Citra Asli`, `Heatmap`, `Overlay`), and agronomic recommendations.
- **Two-Tier OOD Soil Validator (`src/soil_validator.py`)**: checks MobileNetV2 embedding cosine similarity, energy score, confidence/entropy, HSV non-earth color ratio, and surface texture std with selectable sensitivity (`Longgar`, `Seimbang`, `Ketat`) to reject non-soil images.

### Perbandingan (Model Comparison)
- Interactive Plotly training/validation accuracy and loss curves for both models.
- Per-class F1 grouped bar chart, confusion matrix heatmaps, efficiency and overfitting tables, expandable classification reports, and experiment figure gallery.

### Ensiklopedia (Soil Atlas)
- Searchable and filterable reference (by fertility and drainage) for all 8 soil classes, covering texture, pH range, water retention, organic matter, suitable crops, and land management tips.

### Dataset
- Interactive Plotly charts for clean class distribution, train/validation/test composition, and offline augmentation balance, plus original EDA figures from `results/dataset/`.

### Tentang (About)
- Automated experiment conclusion from `results/conclusion.md`, Soil Data V3 cleaning pipeline summary, technical stack, and model architecture cards.

---

## Installation

### Prerequisites

- Python `3.12` (tested with Python `3.12.16`)
- Git
- PDM or pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/Muslim-Asufie/TerraScope.git
cd TerraScope
```

### Step 2: Install Dependencies

Using PDM (uses `pyproject.toml` and `pdm.lock`):

```powershell
pdm install
```

Or using pip inside a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu` so CPU-only PyTorch wheels install cleanly for web deployment and Streamlit Community Cloud.

### Step 3: Verify Model Artifacts

Ensure the following files exist inside `models/`:

```text
models/
├── class_mapping.json
├── class_names.json
├── cnn_model.pth
├── inference_config.json
├── mobilenetv2_model.pth
└── soil_ood_stats.json
```

---

## Usage

### Run Standalone Streamlit App (Recommended & Cloud-Ready)

```powershell
.venv\Scripts\streamlit.exe run dashboard/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

### Run Optional Flask Web Server & REST API

```powershell
.venv\Scripts\python.exe app.py
```

Open `http://localhost:5000`. Available API endpoints:
- `GET /health` : server status, device, and loaded models
- `GET /api/metrics` : JSON experiment metrics and histories
- `GET /api/soils` : soil catalog with optional `q`, `fertility`, and `drainage` filters
- `GET /api/dashboard-status` : checks whether Streamlit is reachable on port `8501`
- `POST /api/predict` : multipart inference with `image` or `sample_slug`, `model` (`mobilenetv2` | `custom_cnn` | `both`), `include_gradcam`, `validate_soil`, and `ood_sensitivity` (`loose` | `balanced` | `strict`)

### Recalibrate the OOD Soil Validator (Optional)

If `dataset/augmented/` is available locally, regenerate `models/soil_ood_stats.json` with:

```powershell
.venv\Scripts\python.exe -m src.soil_validator
```

### Run Automated Tests

```powershell
.venv\Scripts\pytest.exe tests/test_models.py -v
```

### Example Python Prediction

```python
from src.prediction import predict_with_model_key

result = predict_with_model_key(
    model_key="mobilenetv2",
    image_source="static/images/soils/red-soil.png",
    include_gradcam=True,
    validate_soil=True,
    ood_sensitivity="balanced",
)

if result.get("is_soil") is False:
    print("Rejected:", result["error"])
else:
    print("Predicted class:", result["predicted_label"])
    print(f"Confidence: {result['confidence_percent']:.2f}%")
    print(f"Latency: {result['inference_time_ms']:.2f} ms")
```

---

## Live Demo

### Deploy to Streamlit Community Cloud

- **Public Demo:** [TerraScope | Atlas Identifikasi Tanah · Streamlit](https://terrascope-ml.streamlit.app/)

To deploy your own instance:
1. Push this repository to GitHub (keep `models/`, `results/`, `static/images/`, `data/`, `src/`, and `dashboard/`; `dataset/` and `.venv/` are ignored via `.gitignore`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and select **New app**.
3. Set **Branch** to `master`, **Main file path** to `dashboard/streamlit_app.py`, and **Python version** (under Advanced settings) to `3.12`.
4. Click **Deploy**.

---

## Project Structure

```text
TerraScope/
├── .streamlit/
│   └── config.toml                 # Streamlit theme & upload settings
├── dashboard/
│   └── streamlit_app.py            # Standalone 6-page Streamlit app (Cloud entry point)
├── data/
│   └── soil_information.json       # Indonesian agronomic guide for 8 soil classes
├── models/
│   ├── cnn_model.pth               # Trained Custom CNN state_dict
│   ├── mobilenetv2_model.pth       # Trained MobileNetV2 state_dict
│   ├── class_names.json            # Ordered class labels
│   ├── class_mapping.json          # Class-to-index mapping
│   ├── inference_config.json       # Resize, normalization, and model metadata
│   └── soil_ood_stats.json         # Calibrated OOD centroids & thresholds (99.9 KB)
├── notebooks/
│   └── Model_TerraScope.ipynb      # End-to-end training and evaluation notebook
├── results/
│   ├── dataset/                    # EDA CSVs, manifests, and plots
│   ├── cnn/                        # Custom CNN metrics, history, and matrices
│   ├── mobilenetv2/                # MobileNetV2 metrics, history, and matrices
│   ├── comparison/                 # Side-by-side CSVs, best_model.json, and figures
│   ├── gradcam/                    # Grad-CAM visualization outputs
│   ├── dataset_summary.json
│   ├── experiment_summary.json
│   └── conclusion.md
├── src/
│   ├── __init__.py
│   ├── architectures.py            # CustomCNN and MobileNetV2 definitions
│   ├── model_loader.py             # Lazy cached ModelManager and metadata loaders
│   ├── preprocessing.py            # EXIF-aware loading and transforms
│   ├── prediction.py               # Single and comparative inference pipeline
│   ├── gradcam.py                  # Pure-PyTorch Grad-CAM generator
│   └── soil_validator.py           # Two-tier OOD soil image validator
├── static/
│   ├── css/                        # Botanical Field Atlas CSS for Flask
│   ├── js/                         # Client-side JS for Flask
│   └── images/                     # Brand logo.svg and 8 sample soil images
├── templates/                      # Jinja2 templates for Flask
├── tests/
│   └── test_models.py              # Pytest suite (models, Grad-CAM, OOD, Flask, Streamlit)
├── app.py                          # Optional Flask web server & REST API
├── pyproject.toml                  # PDM project configuration
├── pdm.lock                        # Locked dependency versions
├── requirements.txt                # Pip dependencies (CPU PyTorch index)
├── README.md
└── .gitignore
```

---

## Technologies Used

![Python](https://img.shields.io/badge/Python-3.12-1B3B2B?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Torchvision](https://img.shields.io/badge/Torchvision-Vision%20Models-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-1B3B2B?logo=flask&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Static%20Figures-11557C)
![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Tabular%20Data-150458?logo=pandas&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Image%20IO-1B3B2B)
![Pytest](https://img.shields.io/badge/Pytest-Testing-0A9EDC?logo=pytest&logoColor=white)

---

## Future Improvements

1. Train a dedicated binary `Soil vs Non-Soil` gatekeeper model using real-world negative samples (buildings, hands, grass, indoor surfaces, screenshots) to replace heuristic OOD checks.
2. Add soil moisture and lighting robustness benchmarks using outdoor mobile photographs.
3. Support live camera capture and batch CSV export inside the Streamlit app.
4. Benchmark additional compact backbones such as EfficientNet-B0 or ConvNeXt-Tiny.
5. Add post-training calibration (temperature scaling) for more reliable confidence estimates.

---

## References

- gosegomenwe. *Soil Data V3*. Kaggle. [Dataset page](https://www.kaggle.com/datasets/gosegomenwe/soil-data-v3)
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [Paper](https://arxiv.org/abs/1801.04381)
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV. [Paper](https://arxiv.org/abs/1610.02391)
- Liu, W., Wang, X., Owens, J., & Li, Y. (2020). *Energy-based Out-of-distribution Detection*. NeurIPS. [Paper](https://arxiv.org/abs/2010.03759)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

## Contributors

### Project Developer

**Muslim Asufie**

- **NIM:** `202510370110124`
- **Institution:** Universitas Muhammadiyah Malang
- **Course:** Machine Learning (UAP)
- **GitHub:** [Muslim-Asufie](https://github.com/Muslim-Asufie)

---

## License

The source code of TerraScope is released under the MIT License (see `pyproject.toml`). The Soil Data V3 dataset and any third-party pretrained weights remain subject to their respective license terms.

---

## Acknowledgments

- The Soil Data V3 dataset publisher and Kaggle community.
- PyTorch, Torchvision, Streamlit, Flask, and Plotly open-source maintainers.
- The Machine Learning course and teaching assistants at Universitas Muhammadiyah Malang.

---

## Contact

- **Repository:** [TerraScope on GitHub](https://github.com/Muslim-Asufie/TerraScope)
- **Dataset:** [Soil Data V3 on Kaggle](https://www.kaggle.com/datasets/gosegomenwe/soil-data-v3)
- **Live Demo:** [TerraScope | Atlas Identifikasi Tanah · Streamlit](https://terrascope-ml.streamlit.app/)
- **Email:** [mmnaasufie@gmail.com](mailto:mmnaasufie@gmail.com)

---

## Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| Best Test Accuracy | 95.14% (MobileNetV2) |
| Best Validation Accuracy | 96.65% (MobileNetV2) |
| Best Macro F1-Score | 95.01% (MobileNetV2) |
| Models Trained | 2 |
| Soil Classes | 8 |
| Original Source Images | 5,251 |
| Duplicates Removed (SHA-256) | 952 |
| Final Balanced Dataset | 6,006 |
| Held-Out Test Images | 1,462 |
| Fastest Batched Inference | 0.82 ms/image (Custom CNN) |
| Smallest Model | 1.63 MB (Custom CNN) |
| OOD Stats File Size | 99.9 KB (`models/soil_ood_stats.json`) |

</div>

---


