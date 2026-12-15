"""Generate synthetic continuous EEG feature .npz datasets for smoke testing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_project_root() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def generate_synthetic_window(
    is_seizure: bool,
    n_channels: int | None = None,
    fs: float | None = None,
    duration_sec: float | None = None,
    seed: int | None = None,
    amplitude_scale: float = 1.0,
) -> np.ndarray:
    """Create a realistic synthetic 2D [channels, samples] EEG window."""
    _ensure_project_root()
    from src.config import COMMON_BIPOLAR_CHANNELS, NATIVE_FS, WINDOW_SEC

    channels = n_channels if n_channels is not None else len(COMMON_BIPOLAR_CHANNELS)
    sample_rate = float(fs if fs is not None else NATIVE_FS)
    win_sec = float(duration_sec if duration_sec is not None else WINDOW_SEC)

    rng = np.random.default_rng(seed)
    n_samples = round(sample_rate * win_sec)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    window = np.zeros((channels, n_samples), dtype=np.float64)

    for ch in range(channels):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        if is_seizure:
            sig = (
                3.6 * np.sin(2.0 * np.pi * 6.5 * t + phase)
                + 3.0 * np.sin(2.0 * np.pi * 16.0 * t + 0.5 * phase)
                + 1.8 * np.sin(2.0 * np.pi * 28.0 * t)
                + 0.8 * rng.normal(0.0, 1.0, size=n_samples)
            )
        else:
            sig = (
                2.2 * np.sin(2.0 * np.pi * 1.8 * t + phase)
                + 0.5 * np.sin(2.0 * np.pi * 9.5 * t)
                + 0.25 * rng.normal(0.0, 1.0, size=n_samples)
            )
        window[ch] = sig * float(amplitude_scale)

    return window


def generate_sample_dataset(
    subjects: list[str] | None = None,
    processed_dir: Path | None = None,
    windows_per_class: int = 20,
    seed: int | None = None,
    montage: str = "full",
) -> list[Path]:
    """Generate compact continuous feature .npz files with causal rel_log_rms."""
    _ensure_project_root()
    from src.config import (
        ALL_SUBJECTS,
        BASELINE_WINDOW_COUNT,
        COMMON_BIPOLAR_CHANNELS,
        NATIVE_FS,
        NOTCH_FREQ,
        PROCESSED_DIR,
        RANDOM_STATE,
        SEIZURE_8CH_BIPOLAR_CHANNELS,
        SEIZURE_8CH_PROCESSED_DIR,
        TARGET_FS,
        TEST_SUBJECTS,
        TRAIN_NON_SEIZURE_RATIO,
        WINDOW_SEC,
    )
    from src.features import (
        CausalBaselineTracker,
        compute_log_rms,
        extract_features,
    )
    from src.preprocess import preprocess_window_with_filtered

    channel_list = (
        SEIZURE_8CH_BIPOLAR_CHANNELS if montage == "8ch" else COMMON_BIPOLAR_CHANNELS
    )
    default_dir = SEIZURE_8CH_PROCESSED_DIR if montage == "8ch" else PROCESSED_DIR
    target_subjects = subjects if subjects is not None else ALL_SUBJECTS
    test_set = set(TEST_SUBJECTS)
    out_dir = Path(processed_dir) if processed_dir is not None else default_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run_seed = seed if seed is not None else RANDOM_STATE
    saved_paths: list[Path] = []

    for sub_idx, subject in enumerate(target_subjects):
        # Give each synthetic subject a distinct resting amplitude scale to exercise invariance
        subject_scale = 0.5 + 0.6 * sub_idx
        pre_count = max(12, windows_per_class * (TRAIN_NON_SEIZURE_RATIO // 2))
        sz_count = max(8, windows_per_class)
        post_count = max(12, windows_per_class * (TRAIN_NON_SEIZURE_RATIO // 2))
        sequence = [0] * pre_count + [1] * sz_count + [0] * post_count

        tracker = CausalBaselineTracker(window_size=BASELINE_WINDOW_COUNT)
        feats: list[np.ndarray] = []
        raw_clips: list[np.ndarray] = []
        log_rms_history: list[np.ndarray] = []
        in_buffer: list[bool] = []
        ys: list[int] = []

        collar = 2
        for w_idx, label_val in enumerate(sequence):
            win_seed = run_seed + sub_idx * 5000 + w_idx
            raw_win = generate_synthetic_window(
                is_seizure=bool(label_val),
                n_channels=len(channel_list),
                fs=NATIVE_FS,
                duration_sec=WINDOW_SEC,
                seed=win_seed,
                amplitude_scale=subject_scale,
            )
            processed, filtered = preprocess_window_with_filtered(
                raw_win,
                fs=NATIVE_FS,
                target_fs=TARGET_FS,
                notch_freq=NOTCH_FREQ,
            )
            cur_log_rms = compute_log_rms(filtered)
            rel_log_rms = tracker.update(cur_log_rms)
            feat_vec = extract_features(
                processed, fs=TARGET_FS, precomputed_rel_energy=rel_log_rms
            )
            feats.append(feat_vec.astype(np.float32))
            ys.append(label_val)

            in_sz_collar = (pre_count - collar) <= w_idx < (pre_count + sz_count + collar)
            in_buffer.append(in_sz_collar)
            if subject in test_set:
                raw_clips.append(raw_win.astype(np.float32))
                log_rms_history.append(cur_log_rms.astype(np.float32))

        x_feat = np.stack(feats, axis=0)
        y_arr = np.array(ys, dtype=np.int64)
        rec_name = f"{subject}_synthetic.edf"
        timestamps = np.arange(len(y_arr), dtype=np.float64) * WINDOW_SEC
        safe_hours = (int(np.sum(y_arr == 0)) * WINDOW_SEC) / 3600.0

        payload: dict[str, np.ndarray] = {
            "X_feat": x_feat,
            "y": y_arr,
            "in_buffer": np.array(in_buffer, dtype=bool),
            "fs": np.array(TARGET_FS, dtype=np.int64),
            "n_channels": np.array(len(channel_list), dtype=np.int64),
            "montage": np.array(montage),
            "subject": np.array(subject),
            "channels": np.array(channel_list),
            "safe_hours": np.array(safe_hours, dtype=np.float64),
            "is_continuous": np.array(True),
            "recording_ids": np.array([rec_name] * len(y_arr)),
            "timestamps": timestamps,
            "event_recordings": np.array([rec_name]),
            "event_starts": np.array([pre_count * WINDOW_SEC], dtype=np.float64),
            "event_ends": np.array(
                [(pre_count + sz_count) * WINDOW_SEC], dtype=np.float64
            ),
        }

        if subject in test_set:
            clip_start = max(0, pre_count - 6)
            clip_end = min(len(y_arr), pre_count + sz_count + 6)
            warmup_start = max(0, clip_start - BASELINE_WINDOW_COUNT)
            warmup_arr = (
                np.stack(log_rms_history[warmup_start:clip_start], axis=0)
                if clip_start > warmup_start
                else np.empty((0, len(channel_list)), dtype=np.float32)
            )
            payload["live_clip_X"] = np.stack(raw_clips[clip_start:clip_end], axis=0)
            payload["live_clip_y"] = y_arr[clip_start:clip_end]
            payload["live_clip_fs"] = np.array(NATIVE_FS, dtype=np.float64)
            payload["live_clip_rec"] = np.array([rec_name] * (clip_end - clip_start))
            payload["live_clip_timestamps"] = timestamps[clip_start:clip_end]
            payload["live_clip_warmup_log_rms"] = warmup_arr

        out_path = out_dir / f"{subject}.npz"
        np.savez_compressed(out_path, **payload)
        saved_paths.append(out_path)

    return saved_paths


def generate_synthetic_dementia_window(
    group: str = "C",
    n_channels: int | None = None,
    fs: float | None = None,
    duration_sec: float | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Create a synthetic 4s resting-state EEG window in uV for CN, FTD, or AD."""
    _ensure_project_root()
    from src.config import (
        DEMENTIA_CHANNELS_10_20,
        DEMENTIA_TARGET_FS,
        DEMENTIA_WINDOW_SEC,
    )

    channels = n_channels if n_channels is not None else len(DEMENTIA_CHANNELS_10_20)
    sample_rate = float(fs if fs is not None else DEMENTIA_TARGET_FS)
    win_sec = float(duration_sec if duration_sec is not None else DEMENTIA_WINDOW_SEC)

    rng = np.random.default_rng(seed)
    n_samples = round(sample_rate * win_sec)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    window = np.zeros((channels, n_samples), dtype=np.float64)
    grp = group.strip().upper()

    for ch in range(channels):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        if grp == "A":
            # AD-like slowing: elevated 2 Hz delta + 5.5 Hz theta, suppressed alpha
            sig = (
                18.0 * np.sin(2.0 * np.pi * 2.2 * t + phase)
                + 22.0 * np.sin(2.0 * np.pi * 5.5 * t + 0.5 * phase)
                + 5.0 * np.sin(2.0 * np.pi * 10.2 * t)
                + 4.0 * rng.normal(0.0, 1.0, size=n_samples)
            )
        elif grp == "F":
            # FTD-like intermediate frontotemporal theta/alpha mix
            sig = (
                11.0 * np.sin(2.0 * np.pi * 3.0 * t + phase)
                + 15.0 * np.sin(2.0 * np.pi * 6.5 * t + 0.5 * phase)
                + 11.0 * np.sin(2.0 * np.pi * 10.0 * t)
                + 3.5 * rng.normal(0.0, 1.0, size=n_samples)
            )
        else:
            # Healthy (CN): dominant 10 Hz resting alpha
            sig = (
                4.0 * np.sin(2.0 * np.pi * 2.0 * t + phase)
                + 5.0 * np.sin(2.0 * np.pi * 5.5 * t)
                + 24.0 * np.sin(2.0 * np.pi * 10.2 * t + 0.3 * phase)
                + 6.0 * np.sin(2.0 * np.pi * 18.0 * t)
                + 3.0 * rng.normal(0.0, 1.0, size=n_samples)
            )
        window[ch] = sig

    return window


if __name__ == "__main__":
    _ensure_project_root()
    from src.config import PROCESSED_DIR

    paths = generate_sample_dataset()
    print(f"Generated {len(paths)} synthetic .npz files in {PROCESSED_DIR}")
