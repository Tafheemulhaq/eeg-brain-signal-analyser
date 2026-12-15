"""Standalone window inference and session aggregation for resting-state dementia."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_INCONCLUSIVE_HIGH,
    DEMENTIA_INCONCLUSIVE_LOW,
    DEMENTIA_MODEL_PATH,
    DEMENTIA_MULTICLASS_MIN_CONFIDENCE,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_TARGET_FS,
)
from src.dementia_features import (
    extract_dementia_features,
    is_clean_dementia_window,
    preprocess_dementia_window,
)
from src.dementia_model import resolve_existing_dementia_model_path

_DEMENTIA_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def load_dementia_model_bundle(
    model_path: Path | None = None,
    mode: str = "binary",
    model_type: str = "logreg",
    montage: str = "full",
) -> dict[str, Any]:
    """Load and cache a trained dementia model bundle from disk."""
    target_path = (
        Path(model_path)
        if model_path is not None
        else resolve_existing_dementia_model_path(
            mode=mode, model_type=model_type, montage=montage
        )
    )
    resolved = target_path.resolve()
    if resolved not in _DEMENTIA_MODEL_CACHE:
        if not resolved.exists():
            raise FileNotFoundError(
                f"Dementia model not found: {resolved}. "
                f"Run --task dementia --train --mode {mode} --model {model_type} --montage {montage} first."
            )
        _DEMENTIA_MODEL_CACHE[resolved] = joblib.load(resolved)
    return _DEMENTIA_MODEL_CACHE[resolved]


def clear_dementia_model_cache() -> None:
    """Clear in-memory cached dementia model bundles."""
    _DEMENTIA_MODEL_CACHE.clear()


def classify_dementia_probability(
    ad_probability: float,
    inconclusive_low: float = DEMENTIA_INCONCLUSIVE_LOW,
    inconclusive_high: float = DEMENTIA_INCONCLUSIVE_HIGH,
) -> str:
    """Map binary AD probability to Healthy / Inconclusive / AD Risk."""
    prob = float(ad_probability)
    if prob > inconclusive_high:
        return "AD Risk"
    if prob >= inconclusive_low:
        return "Inconclusive"
    return "Healthy"


def classify_dementia_multiclass(
    probabilities: dict[str, float],
    min_confidence: float = DEMENTIA_MULTICLASS_MIN_CONFIDENCE,
) -> str:
    """Map 3-class probabilities {CN, AD, FTD} to Healthy / AD Risk / FTD Risk / Inconclusive."""
    if not probabilities:
        return "Inconclusive"
    top_cls = max(probabilities, key=lambda key: probabilities[key])
    top_prob = float(probabilities[top_cls])
    if top_prob < min_confidence:
        return "Inconclusive"
    if top_cls == "AD":
        return "AD Risk"
    if top_cls == "FTD":
        return "FTD Risk"
    return "Healthy"


def predict_dementia_window(
    window_array: np.ndarray,
    fs: float = DEMENTIA_TARGET_FS,
    notch_freq: float | None = DEMENTIA_NOTCH_FREQ,
    model_path: Path = DEMENTIA_MODEL_PATH,
    model_bundle: dict[str, Any] | None = None,
    inconclusive_low: float | None = None,
    inconclusive_high: float | None = None,
) -> dict[str, Any]:
    """Preprocess a single 2D [channels, samples] 4s EEG window and predict dementia risk."""
    bundle = (
        model_bundle
        if model_bundle is not None
        else load_dementia_model_bundle(model_path=model_path)
    )
    target_fs = float(bundle.get("target_fs", DEMENTIA_TARGET_FS))
    low_thr = float(
        inconclusive_low
        if inconclusive_low is not None
        else bundle.get("inconclusive_low", DEMENTIA_INCONCLUSIVE_LOW)
    )
    high_thr = float(
        inconclusive_high
        if inconclusive_high is not None
        else bundle.get("inconclusive_high", DEMENTIA_INCONCLUSIVE_HIGH)
    )
    min_conf = float(
        bundle.get("multiclass_min_confidence", DEMENTIA_MULTICLASS_MIN_CONFIDENCE)
    )

    filtered = preprocess_dementia_window(
        window_array,
        fs=fs,
        target_fs=target_fs,
        notch_freq=notch_freq,
    )
    ch_names = list(bundle.get("ch_names", DEMENTIA_CHANNELS_10_20))
    expected_channels = bundle.get("n_channels", len(ch_names))
    if filtered.shape[0] != int(expected_channels):
        raise ValueError(
            f"Expected {expected_channels} 10-20 channels, got {filtered.shape[0]}."
        )

    is_clean = is_clean_dementia_window(filtered)
    features = extract_dementia_features(
        filtered, fs=target_fs, ch_names=ch_names
    ).reshape(1, -1)

    clf = bundle["model"]
    class_names: list[str] = list(bundle.get("class_names", ["CN", "AD"]))
    raw_proba = clf.predict_proba(features)[0]

    proba_map: dict[str, float] = {name: 0.0 for name in class_names}
    for col_idx, cls_id in enumerate(clf.classes_):
        idx = int(cls_id)
        if 0 <= idx < len(class_names):
            proba_map[class_names[idx]] = float(raw_proba[col_idx])

    ad_prob = proba_map.get("AD", float(raw_proba[1] if len(raw_proba) > 1 else raw_proba[0]))
    mode = str(bundle.get("mode", "binary"))

    if mode == "binary":
        label = classify_dementia_probability(ad_prob, low_thr, high_thr)
    else:
        label = classify_dementia_multiclass(proba_map, min_confidence=min_conf)

    return {
        "label": label,
        "ad_probability": ad_prob,
        "probabilities": proba_map,
        "is_clean": is_clean,
        "mode": mode,
        "model": str(bundle.get("model_name", "dementia_logreg")),
    }
