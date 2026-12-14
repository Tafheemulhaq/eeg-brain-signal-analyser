"""Feature extraction for 2D [channels, samples] EEG windows."""

from __future__ import annotations

import numpy as np
from scipy import integrate, signal

from src.config import EEG_BANDS, TARGET_FS


def _trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute trapezoidal integral across the last axis (NumPy 1.x/2.x safe)."""
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is not None:
        return trapz_fn(y, x=x, axis=-1)
    return integrate.trapezoid(y, x=x, axis=-1)


def extract_spectral_features(
    window_array: np.ndarray,
    fs: float = TARGET_FS,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
) -> np.ndarray:
    """Compute Welch absolute + relative PSD band powers per channel."""
    nperseg = min(window_array.shape[-1], int(fs))
    freqs, psd = signal.welch(
        window_array,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
    )

    band_powers = []
    for low, high in bands.values():
        mask = (freqs >= low) & (freqs <= high)
        if np.count_nonzero(mask) >= 2:
            power = _trapezoid(psd[..., mask], freqs[mask])
        elif np.count_nonzero(mask) == 1:
            df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
            power = psd[..., mask][..., 0] * df
        else:
            power = np.zeros(window_array.shape[:-1], dtype=np.float64)
        band_powers.append(power)

    # Shape: [channels, n_bands]
    abs_powers = np.stack(band_powers, axis=-1)
    total_power = np.sum(abs_powers, axis=-1, keepdims=True)
    safe_total = np.where(total_power > 1e-12, total_power, 1.0)
    rel_powers = np.where(total_power > 1e-12, abs_powers / safe_total, 0.0)
    return np.concatenate([abs_powers, rel_powers], axis=-1)


def extract_time_domain_features(window_array: np.ndarray) -> np.ndarray:
    """Compute line length, variance, and zero-crossing rate per channel."""
    diffs = np.diff(window_array, axis=-1)
    line_length = np.sum(np.abs(diffs), axis=-1) / max(1, window_array.shape[-1] - 1)

    variance = np.var(window_array, axis=-1)

    signs = np.signbit(window_array)
    zero_crossings = np.sum(signs[..., 1:] != signs[..., :-1], axis=-1) / max(
        1, window_array.shape[-1] - 1
    )

    # Shape: [channels, 3]
    return np.stack([line_length, variance, zero_crossings], axis=-1)


def extract_energy_features(filtered_window: np.ndarray) -> np.ndarray:
    """Extract pre-Z-score log-RMS and log line-length per channel.

    Intended to be called on the bandpass+notch filtered window BEFORE Z-score
    normalization so sudden ictal amplitude/energy increases are preserved.
    Returns a flat 1D vector of shape [channels * 2].
    """
    arr = np.asarray(filtered_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array of shape [channels, samples], got shape {arr.shape}."
        )
    rms = np.sqrt(np.mean(np.square(arr), axis=-1))
    log_rms = np.log10(rms + 1e-12)

    diffs = np.diff(arr, axis=-1)
    raw_ll = np.sum(np.abs(diffs), axis=-1) / max(1, arr.shape[-1] - 1)
    log_ll = np.log10(raw_ll + 1e-12)

    # Shape: [channels, 2] -> flattened [channels * 2]
    return np.stack([log_rms, log_ll], axis=-1).reshape(-1)


def extract_features(
    window_array: np.ndarray,
    fs: float = TARGET_FS,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
    pre_zscore_window: np.ndarray | None = None,
    precomputed_energy: np.ndarray | None = None,
) -> np.ndarray:
    """Extract spectral, relative-power, time-domain, and log-energy features."""
    arr = np.asarray(window_array, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array of shape [channels, samples], got shape {arr.shape}."
        )
    if arr.shape[1] < 2:
        raise ValueError("Window must contain at least 2 samples.")

    spectral = extract_spectral_features(arr, fs=fs, bands=bands)
    temporal = extract_time_domain_features(arr)
    base_feats = np.concatenate([spectral, temporal], axis=-1).reshape(-1)

    if precomputed_energy is not None:
        energy = np.asarray(precomputed_energy, dtype=np.float64).reshape(-1)
    elif pre_zscore_window is not None:
        energy = extract_energy_features(pre_zscore_window)
    else:
        energy = extract_energy_features(arr)

    return np.concatenate([base_feats, energy], axis=0)


def extract_features_batch(
    windows: np.ndarray,
    fs: float = TARGET_FS,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
    energy_features: np.ndarray | None = None,
) -> np.ndarray:
    """Extract feature matrix [n_windows, n_features] from 3D [N, C, T] windows."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D array [n_windows, channels, samples], got shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    if energy_features is not None and len(energy_features) != len(arr):
        raise ValueError(
            f"energy_features length {len(energy_features)} does not match windows {len(arr)}."
        )

    rows = []
    for idx, win in enumerate(arr):
        en = energy_features[idx] if energy_features is not None else None
        rows.append(extract_features(win, fs=fs, bands=bands, precomputed_energy=en))
    return np.vstack(rows)


def get_feature_names(
    n_channels: int,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
) -> list[str]:
    """Return ordered human-readable feature names matching extract_features()."""
    per_ch = (
        [f"psd_{name}" for name in bands]
        + [f"rel_{name}" for name in bands]
        + ["line_length", "variance", "zero_crossing_rate"]
    )
    names: list[str] = []
    for ch_idx in range(n_channels):
        for feat in per_ch:
            names.append(f"ch{ch_idx:02d}_{feat}")
    for ch_idx in range(n_channels):
        names.append(f"ch{ch_idx:02d}_log_rms")
        names.append(f"ch{ch_idx:02d}_log_line_length")
    return names
