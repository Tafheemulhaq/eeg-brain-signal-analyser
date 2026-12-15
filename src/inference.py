"""Standalone window inference, causal baseline tracking, and temporal smoothing."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    BASELINE_WINDOW_COUNT,
    DEFAULT_MODEL_PATH,
    INCONCLUSIVE_HIGH,
    INCONCLUSIVE_LOW,
    MIN_CONSECUTIVE_WINDOWS,
    NATIVE_FS,
    NOTCH_FREQ,
    RECOMMENDED_THRESHOLD,
    SMOOTH_WINDOW,
    TARGET_FS,
)
from src.features import CausalBaselineTracker, compute_log_rms, extract_features
from src.preprocess import preprocess_window_with_filtered

_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and cache a trained model bundle from disk."""
    resolved = Path(model_path).resolve()
    if resolved not in _MODEL_CACHE:
        if not resolved.exists():
            raise FileNotFoundError(
                f"Model file not found: {resolved}. Run training (--train) first."
            )
        _MODEL_CACHE[resolved] = joblib.load(resolved)
    return _MODEL_CACHE[resolved]


def clear_model_cache() -> None:
    """Clear in-memory cached model bundles (useful after retraining)."""
    _MODEL_CACHE.clear()


def predict_window(
    window_array: np.ndarray,
    fs: float = NATIVE_FS,
    notch_freq: float | None = NOTCH_FREQ,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_bundle: dict[str, Any] | None = None,
    inconclusive_low: float | None = None,
    inconclusive_high: float | None = None,
    preprocessed: bool = False,
    baseline_tracker: CausalBaselineTracker | None = None,
    baseline_log_rms: np.ndarray | None = None,
    precomputed_rel_energy: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run preprocessing, feature extraction, and calibrated prediction on a 2D window.

    Args:
        window_array: EEG array of shape [channels, samples].
        fs: Input sampling rate in Hz (e.g., 256 for CHB-MIT, 250 for live hardware).
        notch_freq: Mains notch frequency in Hz (60.0 for CHB-MIT, 50.0 for 50 Hz regions,
            or None to disable).
        model_path: Path to saved joblib model bundle (used if model_bundle is None).
        model_bundle: Optional pre-loaded model bundle dict.
        inconclusive_low: Lower probability bound for "Inconclusive" band.
        inconclusive_high: Upper probability bound for "Inconclusive" band.
        preprocessed: Set True if window_array is already resampled, filtered, and
            Z-score normalized at target_fs.
        baseline_tracker: Optional streaming CausalBaselineTracker updated causally
            with each raw/filtered window's log-RMS.
        baseline_log_rms: Optional static baseline log-RMS vector [channels] used when
            baseline_tracker is None.
        precomputed_rel_energy: Optional precomputed rel_log_rms vector [channels].

    Returns:
        Dictionary with label ("Seizure", "Non-Seizure", or "Inconclusive"),
        calibrated seizure probability, and metadata.
    """
    bundle = model_bundle if model_bundle is not None else load_model_bundle(model_path)
    target_fs = float(bundle.get("target_fs", TARGET_FS))
    low_thr = (
        float(inconclusive_low)
        if inconclusive_low is not None
        else float(bundle.get("inconclusive_low", INCONCLUSIVE_LOW))
    )
    high_thr = (
        float(inconclusive_high)
        if inconclusive_high is not None
        else float(bundle.get("inconclusive_high", INCONCLUSIVE_HIGH))
    )

    if preprocessed:
        processed = np.asarray(window_array, dtype=np.float64)
        if processed.ndim != 2 or not np.all(np.isfinite(processed)):
            raise ValueError(
                "Preprocessed EEG window must be a finite 2D [channels, samples] array."
            )
        filtered = None
        rel_energy = precomputed_rel_energy
    else:
        processed, filtered = preprocess_window_with_filtered(
            window_array,
            fs=fs,
            target_fs=target_fs,
            notch_freq=notch_freq,
        )
        if precomputed_rel_energy is not None:
            rel_energy = precomputed_rel_energy
        elif baseline_tracker is not None:
            rel_energy = baseline_tracker.update(compute_log_rms(filtered))
        else:
            rel_energy = None

    features = extract_features(
        processed,
        fs=target_fs,
        pre_zscore_window=filtered,
        baseline_log_rms=baseline_log_rms,
        precomputed_rel_energy=rel_energy,
    ).reshape(1, -1)

    expected_channels = bundle.get("n_channels")
    if expected_channels is not None and processed.shape[0] != int(expected_channels):
        raise ValueError(
            f"Expected {expected_channels} EEG channels, got {processed.shape[0]}."
        )

    clf = bundle["model"]
    proba = float(clf.predict_proba(features)[0, 1])

    if low_thr <= proba <= high_thr:
        label = "Inconclusive"
        is_seizure: bool | None = None
    elif proba > high_thr:
        label = "Seizure"
        is_seizure = True
    else:
        label = "Non-Seizure"
        is_seizure = False

    return {
        "label": label,
        "probability": proba,
        "is_seizure": is_seizure,
        "model": str(bundle.get("model_name", "seizure_rf")),
        "thresholds": (low_thr, high_thr),
    }


class TemporalSmoother:
    """Causal moving-average + consecutive-window confirmation filter for live streams."""

    def __init__(
        self,
        window_size: int = SMOOTH_WINDOW,
        threshold: float = RECOMMENDED_THRESHOLD,
        inconclusive_low: float = INCONCLUSIVE_LOW,
        min_consecutive: int = MIN_CONSECUTIVE_WINDOWS,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1.")
        self.window_size = int(window_size)
        self.threshold = float(threshold)
        self.inconclusive_low = float(inconclusive_low)
        self.min_consecutive = int(min_consecutive)
        self._buffer: deque[float] = deque(maxlen=self.window_size)
        self._consecutive_above = 0

    def reset(self) -> None:
        """Reset smoothing state (call between independent recordings or time jumps)."""
        self._buffer.clear()
        self._consecutive_above = 0

    def update(self, raw_probability: float) -> dict[str, Any]:
        """Ingest one raw P(seizure) and return smoothed probability and state."""
        raw_p = float(raw_probability)
        self._buffer.append(raw_p)
        smooth_p = float(sum(self._buffer) / len(self._buffer))

        if smooth_p >= self.threshold:
            self._consecutive_above += 1
            if self._consecutive_above >= self.min_consecutive:
                state = "Seizure"
                is_alarm = True
            else:
                state = "Inconclusive"
                is_alarm = False
        elif smooth_p >= self.inconclusive_low:
            self._consecutive_above = 0
            state = "Inconclusive"
            is_alarm = False
        else:
            self._consecutive_above = 0
            state = "Normal"
            is_alarm = False

        return {
            "raw_probability": raw_p,
            "smoothed_probability": smooth_p,
            "state": state,
            "is_alarm": is_alarm,
            "consecutive_above": self._consecutive_above,
        }


class StreamingSeizureDetector:
    """Stateful live EEG detector combining causal baseline tracking & smoothing."""

    def __init__(
        self,
        model_bundle: dict[str, Any] | None = None,
        model_path: Path = DEFAULT_MODEL_PATH,
        baseline_windows: int = BASELINE_WINDOW_COUNT,
        smooth_window: int | None = None,
        threshold: float | None = None,
        inconclusive_low: float | None = None,
        min_consecutive: int | None = None,
    ) -> None:
        self.bundle = (
            model_bundle if model_bundle is not None else load_model_bundle(model_path)
        )
        self.baseline_tracker = CausalBaselineTracker(window_size=baseline_windows)
        self.smoother = TemporalSmoother(
            window_size=int(
                smooth_window
                if smooth_window is not None
                else self.bundle.get("smooth_window", SMOOTH_WINDOW)
            ),
            threshold=float(
                threshold
                if threshold is not None
                else self.bundle.get("recommended_threshold", RECOMMENDED_THRESHOLD)
            ),
            inconclusive_low=float(
                inconclusive_low
                if inconclusive_low is not None
                else self.bundle.get("inconclusive_low", INCONCLUSIVE_LOW)
            ),
            min_consecutive=int(
                min_consecutive
                if min_consecutive is not None
                else self.bundle.get("min_consecutive", MIN_CONSECUTIVE_WINDOWS)
            ),
        )

    def reset(self) -> None:
        """Reset both causal baseline buffer and temporal smoother."""
        self.baseline_tracker.reset()
        self.smoother.reset()

    def seed_baseline(self, warmup_log_rms: np.ndarray) -> None:
        """Seed causal baseline median with preceding resting log-RMS history."""
        self.baseline_tracker.seed(warmup_log_rms)

    def process_window(
        self,
        window_array: np.ndarray,
        fs: float = NATIVE_FS,
        notch_freq: float | None = NOTCH_FREQ,
    ) -> dict[str, Any]:
        """Run end-to-end causal baseline normalization, prediction, and smoothing."""
        pred = predict_window(
            window_array=window_array,
            fs=fs,
            notch_freq=notch_freq,
            model_bundle=self.bundle,
            preprocessed=False,
            baseline_tracker=self.baseline_tracker,
        )
        smoothed = self.smoother.update(pred["probability"])
        return {**pred, **smoothed}


def smooth_probabilities(
    probabilities: np.ndarray,
    recording_ids: np.ndarray | None = None,
    window_size: int = SMOOTH_WINDOW,
) -> np.ndarray:
    """Apply causal moving-average smoothing, resetting at recording boundaries."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError(f"Expected 1D probability array, got shape {probs.shape}.")
    if len(probs) == 0:
        return probs.copy()

    smoothed = np.empty_like(probs)
    smoother = TemporalSmoother(window_size=window_size)
    prev_rec: str | None = None

    for idx, prob in enumerate(probs):
        rec = str(recording_ids[idx]) if recording_ids is not None else "__default__"
        if prev_rec is not None and rec != prev_rec:
            smoother.reset()
        prev_rec = rec
        smoothed[idx] = smoother.update(float(prob))["smoothed_probability"]

    return smoothed


def apply_consecutive_threshold(
    smoothed_probabilities: np.ndarray,
    threshold: float,
    recording_ids: np.ndarray | None = None,
    min_consecutive: int = MIN_CONSECUTIVE_WINDOWS,
) -> np.ndarray:
    """Convert smoothed probabilities into binary alarms requiring consecutive windows."""
    probs = np.asarray(smoothed_probabilities, dtype=np.float64)
    preds = np.zeros(len(probs), dtype=np.int64)
    consec = 0
    prev_rec: str | None = None

    for idx, prob in enumerate(probs):
        rec = str(recording_ids[idx]) if recording_ids is not None else "__default__"
        if prev_rec is not None and rec != prev_rec:
            consec = 0
        prev_rec = rec

        if prob >= threshold:
            consec += 1
            if consec >= min_consecutive:
                preds[idx] = 1
        else:
            consec = 0

    return preds


class ScreeningPanel:
    """Extensible multi-model screening hook for live EEG streams and specialist models."""

    def __init__(self, models: dict[str, dict[str, Any]] | None = None) -> None:
        self._models: dict[str, dict[str, Any]] = dict(models or {})

    def register_model(self, name: str, model_bundle: dict[str, Any]) -> None:
        """Register an additional specialist model bundle under a unique name."""
        self._models[name] = model_bundle

    def screen_window(
        self,
        window_array: np.ndarray,
        fs: float = NATIVE_FS,
        notch_freq: float | None = NOTCH_FREQ,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate one EEG window across all registered screening models."""
        if not self._models:
            default_res = predict_window(window_array, fs=fs, notch_freq=notch_freq)
            return {default_res["model"]: default_res}

        results: dict[str, dict[str, Any]] = {}
        for name, bundle in self._models.items():
            res = predict_window(
                window_array,
                fs=fs,
                notch_freq=notch_freq,
                model_bundle=bundle,
            )
            res["model"] = name
            results[name] = res
        return results
