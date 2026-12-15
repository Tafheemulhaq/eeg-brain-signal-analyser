"""Resting-state EEG preprocessing, artifact gating, and regional feature extraction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import integrate, signal

from src.config import (
    DEMENTIA_ASYMMETRY_PAIRS,
    DEMENTIA_BANDPASS_HIGH,
    DEMENTIA_BANDPASS_LOW,
    DEMENTIA_BANDS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_MAX_PTP_UV,
    DEMENTIA_MIN_STD_UV,
    DEMENTIA_NATIVE_FS,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_REGIONS,
    DEMENTIA_TARGET_FS,
)
from src.preprocess import bandpass_and_notch_filter, resample_window


def _trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute trapezoidal integral across the last axis (NumPy 1.x/2.x safe)."""
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is not None:
        return trapz_fn(y, x=x, axis=-1)
    return integrate.trapezoid(y, x=x, axis=-1)


def preprocess_dementia_window(
    window_array: np.ndarray,
    fs: float = DEMENTIA_NATIVE_FS,
    target_fs: float = DEMENTIA_TARGET_FS,
    lowcut: float = DEMENTIA_BANDPASS_LOW,
    highcut: float = DEMENTIA_BANDPASS_HIGH,
    notch_freq: float | None = DEMENTIA_NOTCH_FREQ,
) -> np.ndarray:
    """Resample (500->256 Hz) and apply 0.5-45 Hz bandpass + 50 Hz notch filter."""
    resampled = resample_window(window_array, orig_fs=fs, target_fs=target_fs)
    return bandpass_and_notch_filter(
        resampled,
        fs=target_fs,
        lowcut=lowcut,
        highcut=highcut,
        notch_freq=notch_freq,
    )


def is_clean_dementia_window(
    window_uv: np.ndarray,
    max_ptp_uv: float = DEMENTIA_MAX_PTP_UV,
    min_std_uv: float = DEMENTIA_MIN_STD_UV,
) -> bool:
    """Reject windows with excessive amplitude (>250 uV) or flatline channels."""
    arr = np.asarray(window_uv, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        return False
    ptp = np.ptp(arr, axis=-1)
    stds = np.std(arr, axis=-1)
    return bool(np.max(ptp) <= max_ptp_uv and np.min(stds) >= min_std_uv)


def _compute_regional_and_asymmetry_features(
    rel_powers: np.ndarray,
    theta_alpha: np.ndarray,
    ch_names: Sequence[str],
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute regional averages, anterior-posterior gradients, and L-R asymmetries."""
    name_to_idx = {str(name).strip().upper(): idx for idx, name in enumerate(ch_names)}

    regional_vals: list[float] = []
    region_means: dict[str, dict[str, float]] = {}

    for reg_name, reg_channels in DEMENTIA_REGIONS.items():
        idxs = [name_to_idx[c] for c in reg_channels if c in name_to_idx]
        if not idxs:
            continue
        mean_delta = float(np.mean(rel_powers[idxs, 0]))
        mean_theta = float(np.mean(rel_powers[idxs, 1]))
        mean_alpha = float(np.mean(rel_powers[idxs, 2]))
        mean_beta = float(np.mean(rel_powers[idxs, 3]))
        mean_ta = float(np.mean(theta_alpha[idxs]))

        region_means[reg_name] = {
            "rel_delta": mean_delta,
            "rel_theta": mean_theta,
            "rel_alpha": mean_alpha,
            "rel_beta": mean_beta,
            "theta_alpha": mean_ta,
        }
        regional_vals.extend(
            [mean_delta, mean_theta, mean_alpha, mean_beta, mean_ta]
        )

    # Anterior-to-posterior gradients (FTD vs AD differentiators)
    gradients: list[float] = []
    if "frontal" in region_means and "posterior" in region_means:
        frontal = region_means["frontal"]
        posterior = region_means["posterior"]
        gradients = [
            frontal["theta_alpha"] - posterior["theta_alpha"],
            frontal["rel_delta"] - posterior["rel_delta"],
            posterior["rel_alpha"] - frontal["rel_alpha"],
        ]

    # Left-right homologous hemispheric asymmetry (adapts to available channel pairs)
    asymmetries: list[float] = []
    for left_ch, right_ch in DEMENTIA_ASYMMETRY_PAIRS:
        if left_ch not in name_to_idx or right_ch not in name_to_idx:
            continue
        l_idx = name_to_idx[left_ch]
        r_idx = name_to_idx[right_ch]

        alpha_asym = float(rel_powers[l_idx, 2] - rel_powers[r_idx, 2])
        ta_l = float(theta_alpha[l_idx])
        ta_r = float(theta_alpha[r_idx])
        ta_asym = (ta_l - ta_r) / (ta_l + ta_r + eps)
        asymmetries.extend([alpha_asym, ta_asym])

    return np.array(regional_vals + gradients + asymmetries, dtype=np.float64)


def extract_dementia_features(
    filtered_window: np.ndarray,
    fs: float = DEMENTIA_TARGET_FS,
    bands: dict[str, tuple[float, float]] = DEMENTIA_BANDS,
    ch_names: Sequence[str] = DEMENTIA_CHANNELS_10_20,
    eps: float = 1e-12,
) -> np.ndarray:
    """Extract per-channel resting-state features plus regional/asymmetry summaries.

    Per-channel features (14 x 19 = 266):
    - 5 relative Welch PSD band powers (delta, theta, alpha, beta, gamma)
    - 3 clinical slowing ratios: Theta/Alpha, Delta/Alpha, (Delta+Theta)/(Alpha+Beta)
    - 3 spectral shape stats (0.5-45 Hz): spectral entropy, median freq, peak freq
    - 3 Hjorth parameters: activity (log10 variance), mobility, complexity

    Window-level spatial summary features (20 + 3 + 16 = 39):
    - 4 scalp regions (frontal, temporal, central, posterior) x 5 means
    - 3 anterior-to-posterior gradients
    - 8 homologous pairs x 2 left-right asymmetries (rel_alpha, Theta/Alpha)
    """
    arr = np.asarray(filtered_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array of shape [channels, samples], got shape {arr.shape}."
        )
    if arr.shape[1] < 8:
        raise ValueError("Window must contain at least 8 samples.")
    if arr.shape[0] != len(ch_names):
        raise ValueError(
            f"Expected {len(ch_names)} channels matching ch_names, got {arr.shape[0]}."
        )

    nperseg = min(arr.shape[-1], round(fs * 2.0))
    freqs, psd = signal.welch(
        arr,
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
            power = np.zeros(arr.shape[:-1], dtype=np.float64)
        band_powers.append(power)

    abs_powers = np.stack(band_powers, axis=-1)  # [C, 5]
    total_power = np.sum(abs_powers, axis=-1, keepdims=True)
    rel_powers = np.where(
        total_power > eps,
        abs_powers / np.maximum(total_power, eps),
        0.0,
    )  # [C, 5]

    rel_delta = rel_powers[..., 0]
    rel_theta = rel_powers[..., 1]
    rel_alpha = rel_powers[..., 2]
    rel_beta = rel_powers[..., 3]

    theta_alpha = rel_theta / (rel_alpha + 1e-6)
    delta_alpha = rel_delta / (rel_alpha + 1e-6)
    slow_fast = (rel_delta + rel_theta) / (rel_alpha + rel_beta + 1e-6)

    f_low = min(low for low, _ in bands.values())
    f_high = max(high for _, high in bands.values())
    spec_mask = (freqs >= f_low) & (freqs <= f_high)
    spec_freqs = freqs[spec_mask]
    spec_psd = psd[..., spec_mask]

    psd_sum = np.sum(spec_psd, axis=-1, keepdims=True)
    norm_psd = np.where(
        psd_sum > eps,
        spec_psd / np.maximum(psd_sum, eps),
        1.0 / max(1, spec_psd.shape[-1]),
    )
    n_bins = max(2, spec_psd.shape[-1])
    spec_entropy = -np.sum(
        norm_psd * np.log2(np.maximum(norm_psd, eps)), axis=-1
    ) / np.log2(n_bins)

    cum_psd = np.cumsum(norm_psd, axis=-1)
    median_idx = np.argmax(cum_psd >= 0.5, axis=-1)
    median_freq = spec_freqs[median_idx]
    peak_idx = np.argmax(spec_psd, axis=-1)
    peak_freq = spec_freqs[peak_idx]

    dx = np.diff(arr, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var_x = np.var(arr, axis=-1)
    var_dx = np.var(dx, axis=-1)
    var_ddx = np.var(ddx, axis=-1)

    hjorth_activity = np.log10(var_x + eps)
    hjorth_mobility = np.sqrt(var_dx / (var_x + eps))
    mobility_dx = np.sqrt(var_ddx / (var_dx + eps))
    hjorth_complexity = mobility_dx / (hjorth_mobility + 1e-6)

    per_channel = np.concatenate(
        [
            rel_powers,
            np.stack(
                [
                    theta_alpha,
                    delta_alpha,
                    slow_fast,
                    spec_entropy,
                    median_freq,
                    peak_freq,
                    hjorth_activity,
                    hjorth_mobility,
                    hjorth_complexity,
                ],
                axis=-1,
            ),
        ],
        axis=-1,
    )

    spatial = _compute_regional_and_asymmetry_features(
        rel_powers=rel_powers,
        theta_alpha=theta_alpha,
        ch_names=ch_names,
    )
    return np.concatenate([per_channel.reshape(-1), spatial], axis=0)


def extract_dementia_features_batch(
    windows: np.ndarray,
    fs: float = DEMENTIA_TARGET_FS,
    bands: dict[str, tuple[float, float]] = DEMENTIA_BANDS,
    ch_names: Sequence[str] = DEMENTIA_CHANNELS_10_20,
) -> np.ndarray:
    """Extract [n_windows, n_features] from 3D [N, C, T] filtered windows."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D array [n_windows, channels, samples], got shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    return np.vstack(
        [
            extract_dementia_features(win, fs=fs, bands=bands, ch_names=ch_names)
            for win in arr
        ]
    )


def get_dementia_feature_names(
    n_channels: int = len(DEMENTIA_CHANNELS_10_20),
    bands: dict[str, tuple[float, float]] = DEMENTIA_BANDS,
    ch_names: Sequence[str] = DEMENTIA_CHANNELS_10_20,
) -> list[str]:
    """Return ordered human-readable feature names matching extract_dementia_features()."""
    per_ch = [f"rel_{name}" for name in bands] + [
        "theta_alpha_ratio",
        "delta_alpha_ratio",
        "slow_fast_ratio",
        "spectral_entropy",
        "median_freq",
        "peak_freq",
        "hjorth_activity",
        "hjorth_mobility",
        "hjorth_complexity",
    ]
    names: list[str] = []
    for ch_idx in range(n_channels):
        ch_label = ch_names[ch_idx] if ch_idx < len(ch_names) else f"ch{ch_idx:02d}"
        for feat in per_ch:
            names.append(f"{ch_label}_{feat}")

    present_set = {str(ch).strip().upper() for ch in ch_names[:n_channels]}
    present_regions: list[str] = []
    for reg_name, reg_channels in DEMENTIA_REGIONS.items():
        if any(ch in present_set for ch in reg_channels):
            present_regions.append(reg_name)
            for stat in ("rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha"):
                names.append(f"reg_{reg_name}_{stat}")

    if "frontal" in present_regions and "posterior" in present_regions:
        names.extend(
            [
                "frontal_minus_posterior_theta_alpha",
                "frontal_minus_posterior_delta",
                "posterior_minus_frontal_alpha",
            ]
        )

    for left_ch, right_ch in DEMENTIA_ASYMMETRY_PAIRS:
        if left_ch in present_set and right_ch in present_set:
            names.append(f"asym_{left_ch}_{right_ch}_rel_alpha")
            names.append(f"asym_{left_ch}_{right_ch}_theta_alpha")

    return names
