"""Feature extraction and causal baseline-relative energy normalization."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy import integrate, signal

from src.config import BASELINE_WINDOW_COUNT, EEG_BANDS, TARGET_FS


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


def compute_log_rms(filtered_window: np.ndarray) -> np.ndarray:
    """Compute per-channel log10-RMS on a filtered (pre-Z-score) 2D EEG window."""
    arr = np.asarray(filtered_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array of shape [channels, samples], got shape {arr.shape}."
        )
    rms = np.sqrt(np.mean(np.square(arr), axis=-1))
    return np.log10(rms + 1e-12)


class CausalBaselineTracker:
    """Causal rolling-median tracker for per-channel log-RMS energy.

    Maintains up to ``window_size`` (default 150 windows = 5 minutes) of preceding
    log-RMS vectors within the same recording so ``rel_log_rms[t]`` is strictly
    causal (uses ``t-150 .. t-1``, never future windows) and invariant to constant
    inter-patient resting voltage scaling.
    """

    def __init__(self, window_size: int = BASELINE_WINDOW_COUNT) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        self.window_size = int(window_size)
        self._history: deque[np.ndarray] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        """Clear baseline history (must be called at each EDF recording boundary)."""
        self._history.clear()

    def seed(self, log_rms_history: np.ndarray) -> None:
        """Seed the buffer with preceding log-RMS vectors [n_warmup, channels]."""
        arr = np.asarray(log_rms_history, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D warmup log_rms array, got shape {arr.shape}."
            )
        self.reset()
        for row in arr[-self.window_size :]:
            self._history.append(row.copy())

    def current_baseline(self) -> np.ndarray | None:
        """Return the current per-channel causal median log-RMS, or None if empty."""
        if not self._history:
            return None
        return np.median(np.stack(self._history, axis=0), axis=0)

    def update(self, log_rms: np.ndarray) -> np.ndarray:
        """Compute rel_log_rms = log_rms - baseline_median, then append log_rms."""
        vec = np.asarray(log_rms, dtype=np.float64).reshape(-1)
        baseline = self.current_baseline()
        if baseline is None:
            rel = np.zeros_like(vec)
        else:
            rel = vec - baseline
        self._history.append(vec.copy())
        return rel


def extract_features(
    window_array: np.ndarray,
    fs: float = TARGET_FS,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
    pre_zscore_window: np.ndarray | None = None,
    baseline_log_rms: np.ndarray | None = None,
    precomputed_rel_energy: np.ndarray | None = None,
) -> np.ndarray:
    """Extract Z-scored spectral/time-domain features plus causal rel_log_rms."""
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

    if precomputed_rel_energy is not None:
        rel_energy = np.asarray(precomputed_rel_energy, dtype=np.float64).reshape(-1)
    elif pre_zscore_window is not None:
        cur_log_rms = compute_log_rms(pre_zscore_window)
        if baseline_log_rms is not None:
            base = np.asarray(baseline_log_rms, dtype=np.float64).reshape(-1)
            rel_energy = cur_log_rms - base
        else:
            # Graceful fallback for standalone single-window calls without history
            rel_energy = np.zeros_like(cur_log_rms)
    else:
        rel_energy = np.zeros(arr.shape[0], dtype=np.float64)

    return np.concatenate([base_feats, rel_energy], axis=0)


def extract_features_batch(
    windows: np.ndarray,
    fs: float = TARGET_FS,
    bands: dict[str, tuple[float, float]] = EEG_BANDS,
    rel_energy_features: np.ndarray | None = None,
) -> np.ndarray:
    """Extract feature matrix [n_windows, n_features] from 3D [N, C, T] windows."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D array [n_windows, channels, samples], got shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    if rel_energy_features is not None and len(rel_energy_features) != len(arr):
        raise ValueError(
            f"rel_energy_features length {len(rel_energy_features)} does not match windows {len(arr)}."
        )

    rows = []
    for idx, win in enumerate(arr):
        rel = rel_energy_features[idx] if rel_energy_features is not None else None
        rows.append(
            extract_features(win, fs=fs, bands=bands, precomputed_rel_energy=rel)
        )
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
        names.append(f"ch{ch_idx:02d}_rel_log_rms")
    return names
