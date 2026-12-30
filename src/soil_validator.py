"""Two-tier out-of-distribution (OOD) soil image validator using MobileNetV2 features."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src import MODELS_DIR, PROJECT_ROOT
from src.model_loader import get_model_manager
from src.preprocessing import get_eval_transform, load_image, preprocess_image

DEFAULT_OOD_STATS_PATH = MODELS_DIR / "soil_ood_stats.json"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "augmented"

SENSITIVITY_PRESETS: dict[str, dict[str, float | int]] = {
    "loose": {
        "min_texture_std": 0.010,
        "max_non_earth_ratio": 0.62,
        "hard_min_cosine": 0.30,
        "soft_min_cosine": 0.37,
        "soft_max_energy": 0.80,
        "soft_min_confidence": 0.32,
        "soft_max_entropy": 0.78,
        "soft_max_non_earth": 0.25,
        "min_soft_hits_to_reject": 2,
    },
    "balanced": {
        "min_texture_std": 0.015,
        "max_non_earth_ratio": 0.50,
        "hard_min_cosine": 0.35,
        "soft_min_cosine": 0.42,
        "soft_max_energy": 0.00,
        "soft_min_confidence": 0.42,
        "soft_max_entropy": 0.68,
        "soft_max_non_earth": 0.15,
        "min_soft_hits_to_reject": 2,
    },
    "strict": {
        "min_texture_std": 0.022,
        "max_non_earth_ratio": 0.35,
        "hard_min_cosine": 0.40,
        "soft_min_cosine": 0.47,
        "soft_max_energy": -0.30,
        "soft_min_confidence": 0.55,
        "soft_max_entropy": 0.52,
        "soft_max_non_earth": 0.10,
        "min_soft_hits_to_reject": 2,
    },
}


def _normalize_sensitivity(sensitivity: str) -> str:
    key = (sensitivity or "balanced").strip().lower()
    if key in {"longgar", "loose"}:
        return "loose"
    if key in {"ketat", "strict"}:
        return "strict"
    return "balanced"


def _rgb_to_hsv_numpy(rgb_float: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an HxWx3 float RGB array in [0, 1] to H (degrees), S, V arrays."""
    r = rgb_float[:, :, 0]
    g = rgb_float[:, :, 1]
    b = rgb_float[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-6

    mask_r = nonzero & (cmax == r)
    mask_g = nonzero & (cmax == g)
    mask_b = nonzero & (cmax == b)

    h[mask_r] = (60.0 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360.0
    h[mask_g] = 60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120.0
    h[mask_b] = 60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def compute_visual_signals(pil_image: Image.Image, size: int = 224) -> dict[str, float]:
    """Compute lightweight texture and non-earth color ratios on a resized RGB image."""
    resized = pil_image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    texture_std = float(np.std(gray))

    h, s, v = _rgb_to_hsv_numpy(rgb)
    # Saturated green, cyan, blue, purple, and magenta pixels rarely represent bare soil.
    non_earth_mask = (s >= 0.35) & (v >= 0.22) & (h >= 75.0) & (h <= 320.0)
    non_earth_ratio = float(np.mean(non_earth_mask))

    return {
        "texture_std": round(texture_std, 5),
        "non_earth_ratio": round(non_earth_ratio, 5),
    }


def extract_mobilenet_embedding_and_logits(
    model: nn.Module,
    input_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run MobileNetV2 once and return (pooled_embedding, logits)."""
    features = model.features(input_tensor)
    pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
    logits = model.classifier(pooled)
    return pooled, logits


def _compute_distribution_signals(
    embeddings: np.ndarray,
    logits: np.ndarray,
    centroids: np.ndarray,
) -> dict[str, np.ndarray]:
    emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_unit = embeddings / np.maximum(emb_norms, 1e-8)
    sims = emb_unit @ centroids.T
    max_cosine = np.max(sims, axis=1)

    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)

    logsumexp = max_logits.squeeze(1) + np.log(np.sum(exp_shifted, axis=1))
    energy_score = -logsumexp

    max_confidence = np.max(probs, axis=1)
    num_classes = probs.shape[1]
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
    normalized_entropy = entropy / math.log(max(num_classes, 2))

    return {
        "cosine_similarity": max_cosine,
        "energy_score": energy_score,
        "max_confidence": max_confidence,
        "normalized_entropy": normalized_entropy,
    }


def calibrate_ood_stats(
    dataset_dir: Path | None = None,
    output_path: Path | None = None,
    max_per_class: int = 150,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute class centroids, empirical percentiles, and sensitivity presets."""
    source_dir = dataset_dir or DEFAULT_DATASET_DIR
    target_path = output_path or DEFAULT_OOD_STATS_PATH

    if not source_dir.exists():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {source_dir}")

    manager = get_model_manager()
    model = manager.get_model("mobilenetv2")
    model.eval()
    transform = get_eval_transform(manager.config)
    device = manager.device
    class_names = manager.class_names

    all_embeddings: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []
    texture_values: list[float] = []
    non_earth_values: list[float] = []
    class_counts: dict[str, int] = {}

    for class_idx, class_name in enumerate(class_names):
        class_dir = source_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")

        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        )[:max_per_class]
        class_counts[class_name] = len(files)

        tensors: list[torch.Tensor] = []
        for path in files:
            pil_img = load_image(path)
            vis = compute_visual_signals(pil_img)
            texture_values.append(vis["texture_std"])
            non_earth_values.append(vis["non_earth_ratio"])
            tensors.append(transform(pil_img))

            if len(tensors) == batch_size:
                batch = torch.stack(tensors, dim=0).to(device)
                with torch.inference_mode():
                    emb, log = extract_mobilenet_embedding_and_logits(model, batch)
                all_embeddings.append(emb.cpu().numpy())
                all_logits.append(log.cpu().numpy())
                all_labels.extend([class_idx] * len(tensors))
                tensors.clear()

        if tensors:
            batch = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode():
                emb, log = extract_mobilenet_embedding_and_logits(model, batch)
            all_embeddings.append(emb.cpu().numpy())
            all_logits.append(log.cpu().numpy())
            all_labels.extend([class_idx] * len(tensors))
            tensors.clear()

    emb_arr = np.vstack(all_embeddings)
    logits_arr = np.vstack(all_logits)
    labels_arr = np.asarray(all_labels, dtype=np.int64)

    centroids_list: list[np.ndarray] = []
    for class_idx in range(len(class_names)):
        cls_emb = emb_arr[labels_arr == class_idx]
        mean_vec = np.mean(cls_emb, axis=0)
        mean_vec = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8)
        centroids_list.append(mean_vec)
    centroids = np.vstack(centroids_list)

    signals = _compute_distribution_signals(emb_arr, logits_arr, centroids)
    tex_arr = np.asarray(texture_values, dtype=np.float32)
    non_earth_arr = np.asarray(non_earth_values, dtype=np.float32)

    def _pct(arr: np.ndarray, q: float) -> float:
        return round(float(np.percentile(arr, q)), 6)

    percentiles = {
        "cosine_similarity": {
            "p01": _pct(signals["cosine_similarity"], 1),
            "p05": _pct(signals["cosine_similarity"], 5),
            "p50": _pct(signals["cosine_similarity"], 50),
            "p95": _pct(signals["cosine_similarity"], 95),
        },
        "energy_score": {
            "p05": _pct(signals["energy_score"], 5),
            "p50": _pct(signals["energy_score"], 50),
            "p95": _pct(signals["energy_score"], 95),
            "p99": _pct(signals["energy_score"], 99),
        },
        "max_confidence": {
            "p01": _pct(signals["max_confidence"], 1),
            "p05": _pct(signals["max_confidence"], 5),
            "p50": _pct(signals["max_confidence"], 50),
        },
        "normalized_entropy": {
            "p50": _pct(signals["normalized_entropy"], 50),
            "p95": _pct(signals["normalized_entropy"], 95),
            "p99": _pct(signals["normalized_entropy"], 99),
        },
        "non_earth_ratio": {
            "p50": _pct(non_earth_arr, 50),
            "p95": _pct(non_earth_arr, 95),
            "p99": _pct(non_earth_arr, 99),
        },
        "texture_std": {
            "p01": _pct(tex_arr, 1),
            "p05": _pct(tex_arr, 5),
            "p50": _pct(tex_arr, 50),
        },
    }

    payload = {
        "model": "mobilenetv2",
        "feature_dim": int(centroids.shape[1]),
        "num_classes": len(class_names),
        "class_names": class_names,
        "sampled_images_total": int(len(labels_arr)),
        "sampled_per_class": class_counts,
        "percentiles": percentiles,
        "thresholds": dict(SENSITIVITY_PRESETS["balanced"]),
        "sensitivity_presets": SENSITIVITY_PRESETS,
        "centroids": [[round(float(x), 6) for x in row] for row in centroids],
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    load_ood_stats.cache_clear()
    return payload


@lru_cache(maxsize=2)
def load_ood_stats(path: str | None = None) -> dict[str, Any]:
    """Load and cache calibrated OOD statistics from models/soil_ood_stats.json."""
    target = Path(path) if path else DEFAULT_OOD_STATS_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    data["_centroids_np"] = np.asarray(data["centroids"], dtype=np.float32)
    return data


def _resolve_thresholds(stats: dict[str, Any], sensitivity: str) -> tuple[str, dict[str, float | int]]:
    mode = _normalize_sensitivity(sensitivity)
    presets = stats.get("sensitivity_presets") or SENSITIVITY_PRESETS
    if mode in presets:
        return mode, dict(presets[mode])
    return mode, dict(SENSITIVITY_PRESETS[mode])


def validate_soil_image(
    image_source: str | Path | Image.Image | BinaryIO | bytes,
    stats_path: Path | None = None,
    sensitivity: str = "balanced",
) -> dict[str, Any]:
    """Validate whether an input image resembles soil using 2-tier hard + soft OOD rules."""
    stats = load_ood_stats(str(stats_path) if stats_path else None)
    mode, thresholds = _resolve_thresholds(stats, sensitivity)
    centroids = stats["_centroids_np"]

    manager = get_model_manager()
    model = manager.get_model("mobilenetv2")
    model.eval()

    pil_image, input_tensor = preprocess_image(image_source, config=manager.config)
    visual = compute_visual_signals(pil_image)

    input_tensor = input_tensor.to(manager.device)
    with torch.inference_mode():
        emb, logits = extract_mobilenet_embedding_and_logits(model, input_tensor)

    signals = _compute_distribution_signals(
        emb.cpu().numpy(),
        logits.cpu().numpy(),
        centroids,
    )

    metrics = {
        "cosine_similarity": round(float(signals["cosine_similarity"][0]), 4),
        "energy_score": round(float(signals["energy_score"][0]), 4),
        "max_confidence": round(float(signals["max_confidence"][0]), 4),
        "normalized_entropy": round(float(signals["normalized_entropy"][0]), 4),
        "non_earth_ratio": round(float(visual["non_earth_ratio"]), 4),
        "texture_std": round(float(visual["texture_std"]), 4),
    }

    hard_reasons: list[str] = []
    if metrics["texture_std"] < float(thresholds["min_texture_std"]):
        hard_reasons.append(
            f"Citra terlalu polos atau minim tekstur permukaan "
            f"(tekstur {metrics['texture_std']:.4f} < batas {float(thresholds['min_texture_std']):.4f})."
        )
    if metrics["non_earth_ratio"] > float(thresholds["max_non_earth_ratio"]):
        hard_reasons.append(
            f"Proporsi warna non-tanah terlalu dominan "
            f"({metrics['non_earth_ratio'] * 100:.1f}% > batas {float(thresholds['max_non_earth_ratio']) * 100:.1f}%)."
        )
    if metrics["cosine_similarity"] < float(thresholds["hard_min_cosine"]):
        hard_reasons.append(
            f"Pola fitur jauh dari delapan kelas tanah "
            f"(cosine similarity {metrics['cosine_similarity']:.3f} < batas keras {float(thresholds['hard_min_cosine']):.3f})."
        )

    soft_reasons: list[str] = []
    if metrics["cosine_similarity"] < float(thresholds["soft_min_cosine"]):
        soft_reasons.append(
            f"Kemiripan fitur di zona batas "
            f"(cosine similarity {metrics['cosine_similarity']:.3f} < {float(thresholds['soft_min_cosine']):.3f})."
        )
    if metrics["energy_score"] > float(thresholds["soft_max_energy"]):
        soft_reasons.append(
            f"Aktivasi fitur agak lemah "
            f"(energy score {metrics['energy_score']:.2f} > {float(thresholds['soft_max_energy']):.2f})."
        )
    if (
        metrics["max_confidence"] < float(thresholds["soft_min_confidence"])
        or metrics["normalized_entropy"] > float(thresholds["soft_max_entropy"])
    ):
        soft_reasons.append(
            f"Prediksi kurang meyakinkan "
            f"(confidence {metrics['max_confidence'] * 100:.1f}%, entropi {metrics['normalized_entropy']:.3f})."
        )
    if metrics["non_earth_ratio"] > float(thresholds["soft_max_non_earth"]):
        soft_reasons.append(
            f"Terdapat cukup banyak warna non-tanah "
            f"({metrics['non_earth_ratio'] * 100:.1f}% > {float(thresholds['soft_max_non_earth']) * 100:.1f}%)."
        )

    min_soft_hits = int(thresholds.get("min_soft_hits_to_reject", 2))
    is_soil = (len(hard_reasons) == 0) and (len(soft_reasons) < min_soft_hits)

    if is_soil:
        reasons: list[str] = []
        message = "Citra lolos validasi visual dan fitur tanah."
    else:
        reasons = hard_reasons + soft_reasons
        message = (
            "Citra ditolak karena tidak menyerupai foto permukaan tanah. "
            "Jika ini benar foto tanah, coba mode sensitivitas Longgar atau unggah foto jarak lebih dekat."
        )

    # Provide UI-friendly threshold summary including backwards-compatible keys.
    display_thresholds = dict(thresholds)
    display_thresholds["min_cosine_similarity"] = thresholds["hard_min_cosine"]
    display_thresholds["max_energy_score"] = thresholds["soft_max_energy"]
    display_thresholds["min_confidence"] = thresholds["soft_min_confidence"]
    display_thresholds["max_normalized_entropy"] = thresholds["soft_max_entropy"]

    return {
        "is_soil": is_soil,
        "sensitivity": mode,
        "hard_reasons": hard_reasons,
        "soft_reasons": soft_reasons,
        "reasons": reasons,
        "message": message,
        "metrics": metrics,
        "thresholds": display_thresholds,
    }


if __name__ == "__main__":
    result = calibrate_ood_stats()
    print(f"Saved OOD stats to: {DEFAULT_OOD_STATS_PATH}")
    print(f"Sampled images total: {result['sampled_images_total']}")
    print("Balanced thresholds:", json.dumps(result["thresholds"], indent=2))
