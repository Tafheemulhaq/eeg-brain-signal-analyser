"""Signal preprocessing utilities operating on 2D [channels, samples] arrays."""

from __future__ import annotations

import numpy as np
from scipy import signal

from src.config import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    FILTER_ORDER,
    NATIVE_FS,
    NOTCH_FREQ,
    NOTCH_Q,
    TARGET_FS,
)


def _validate_2d_window(window_array: np.ndarray) -> np.ndarray:
    """Validate and convert an EEG window into a finite 2D float64 array."""
    arr = np.asarray(window_array, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array of shape [channels, samples], got shape {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] < 8:
        raise ValueError(
            f"Window shape {arr.shape} is too small for filtering and preprocessing."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input EEG window contains NaN or infinite values.")
    return arr


def resample_window(
    window_array: np.ndarray,
    orig_fs: float = NATIVE_FS,
    target_fs: float = TARGET_FS,
) -> np.ndarray:
    """Resample a 2D [channels, samples] EEG window from orig_fs to target_fs."""
    arr = _validate_2d_window(window_array)
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError("Sampling frequencies must be positive.")
    if np.isclose(orig_fs, target_fs):
        return arr.copy()

    target_samples = max(1, round(arr.shape[1] * float(target_fs) / float(orig_fs)))
    resampled = signal.resample(arr, target_samples, axis=-1)
    return np.asarray(resampled, dtype=np.float64)


def bandpass_and_notch_filter(
    window_array: np.ndarray,
    fs: float = TARGET_FS,
    lowcut: float = BANDPASS_LOW,
    highcut: float = BANDPASS_HIGH,
    notch_freq: float | None = NOTCH_FREQ,
    order: int = FILTER_ORDER,
    notch_q: float = NOTCH_Q,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass and optional mains notch filter."""
    arr = _validate_2d_window(window_array)
    nyquist = 0.5 * fs
    if not (0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Invalid bandpass range ({lowcut}, {highcut}) for fs={fs} Hz (Nyquist={nyquist} Hz)."
        )

    sos = signal.butter(
        order,
        [lowcut / nyquist, highcut / nyquist],
        btype="bandpass",
        output="sos",
    )
    # Use padlen smaller than short 2-second windows if needed
    padlen = min(3 * (2 * len(sos) + 1), arr.shape[1] - 1)
    filtered = signal.sosfiltfilt(sos, arr, axis=-1, padlen=padlen)

    if notch_freq is not None and 0 < notch_freq < nyquist:
        b_notch, a_notch = signal.iirnotch(notch_freq, notch_q, fs=fs)
        notch_padlen = min(3 * max(len(a_notch), len(b_notch)), filtered.shape[1] - 1)
        filtered = signal.filtfilt(
            b_notch, a_notch, filtered, axis=-1, padlen=notch_padlen
        )

    return np.asarray(filtered, dtype=np.float64)


def zscore_normalize(window_array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply per-channel Z-score normalization across the time axis."""
    arr = _validate_2d_window(window_array)
    mean = np.mean(arr, axis=-1, keepdims=True)
    std = np.std(arr, axis=-1, keepdims=True)
    safe_std = np.where(std < eps, 1.0, std)
    normalized = (arr - mean) / safe_std
    # Zero out flat channels explicitly so they do not carry floating-point noise
    return np.where(std < eps, 0.0, normalized)


def filter_window(
    window_array: np.ndarray,
    fs: float = NATIVE_FS,
    target_fs: float = TARGET_FS,
    lowcut: float = BANDPASS_LOW,
    highcut: float = BANDPASS_HIGH,
    notch_freq: float | None = NOTCH_FREQ,
) -> np.ndarray:
    """Resample and apply bandpass + notch filtering without Z-score normalization."""
    resampled = resample_window(window_array, orig_fs=fs, target_fs=target_fs)
    return bandpass_and_notch_filter(
        resampled,
        fs=target_fs,
        lowcut=lowcut,
        highcut=highcut,
        notch_freq=notch_freq,
    )


def preprocess_window_with_filtered(
    window_array: np.ndarray,
    fs: float = NATIVE_FS,
    target_fs: float = TARGET_FS,
    lowcut: float = BANDPASS_LOW,
    highcut: float = BANDPASS_HIGH,
    notch_freq: float | None = NOTCH_FREQ,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (zscored_window, filtered_pre_zscore_window) for a 2D EEG window."""
    filtered = filter_window(
        window_array,
        fs=fs,
        target_fs=target_fs,
        lowcut=lowcut,
        highcut=highcut,
        notch_freq=notch_freq,
    )
    return zscore_normalize(filtered), filtered


def preprocess_window(
    window_array: np.ndarray,
    fs: float = NATIVE_FS,
    target_fs: float = TARGET_FS,
    lowcut: float = BANDPASS_LOW,
    highcut: float = BANDPASS_HIGH,
    notch_freq: float | None = NOTCH_FREQ,
) -> np.ndarray:
    """Run full preprocessing: resample -> bandpass + notch -> per-channel Z-score."""
    normalized, _ = preprocess_window_with_filtered(
        window_array,
        fs=fs,
        target_fs=target_fs,
        lowcut=lowcut,
        highcut=highcut,
        notch_freq=notch_freq,
    )
    return normalized
