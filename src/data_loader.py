"""Streaming CHB-MIT summary parser, channel cleaner, and compact feature extractor."""

from __future__ import annotations

import gc
import re
from pathlib import Path

import mne
import numpy as np

from src.config import (
    BASELINE_WINDOW_COUNT,
    COMMON_BIPOLAR_CHANNELS,
    DEFAULT_MODEL_PATH,
    NATIVE_FS,
    NOTCH_FREQ,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_CHBMIT_DIR,
    SEIZURE_8CH_BIPOLAR_CHANNELS,
    SEIZURE_8CH_MODEL_PATH,
    SEIZURE_8CH_PROCESSED_DIR,
    SEIZURE_BUFFER_SEC,
    TARGET_FS,
    TRAIN_NON_SEIZURE_RATIO,
    WINDOW_SEC,
)
from src.features import (
    CausalBaselineTracker,
    compute_log_rms,
    extract_features,
)
from src.montage import derive_chbmit_8ch_bipolar
from src.preprocess import preprocess_window_with_filtered


def get_seizure_processed_dir(montage: str = "full") -> Path:
    """Return processed directory for 'full' (18-ch) or '8ch' seizure montage."""
    if montage == "8ch":
        return SEIZURE_8CH_PROCESSED_DIR
    if montage == "full":
        return PROCESSED_DIR
    raise ValueError(f"Unsupported montage '{montage}'. Choose 'full' or '8ch'.")


def get_seizure_model_path(montage: str = "full") -> Path:
    """Return model path for 'full' (18-ch) or '8ch' seizure montage."""
    if montage == "8ch":
        return SEIZURE_8CH_MODEL_PATH
    if montage == "full":
        return DEFAULT_MODEL_PATH
    raise ValueError(f"Unsupported montage '{montage}'. Choose 'full' or '8ch'.")

_FILE_RE = re.compile(r"^File\s+Name:\s*(.+?\.edf)\s*$", re.IGNORECASE)
_SEIZURE_START_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+Start\s+Time:\s*(\d+)\s*seconds", re.IGNORECASE
)
_SEIZURE_END_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+End\s+Time:\s*(\d+)\s*seconds", re.IGNORECASE
)

_EXCLUDED_CHANNEL_TOKENS = (
    "ECG",
    "EKG",
    "VNS",
    "LOC",
    "ROC",
    "EOG",
    "EMG",
    "RESP",
    "PHOTIC",
)


def parse_summary_file(summary_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Parse a CHB-MIT chbXX-summary.txt file into {edf_filename: [(start, end), ...]}."""
    summary_path = Path(summary_path)
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    annotations: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    pending_starts: list[int] = []
    pending_ends: list[int] = []

    def _flush_current() -> None:
        if current_file is None:
            return
        pairs = list(zip(pending_starts, pending_ends))
        annotations[current_file] = pairs

    with summary_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            file_match = _FILE_RE.match(line)
            if file_match:
                _flush_current()
                current_file = file_match.group(1).strip()
                pending_starts = []
                pending_ends = []
                continue

            if current_file is None:
                continue

            start_match = _SEIZURE_START_RE.match(line)
            if start_match:
                pending_starts.append(int(start_match.group(1)))
                continue

            end_match = _SEIZURE_END_RE.match(line)
            if end_match:
                pending_ends.append(int(end_match.group(1)))

    _flush_current()
    return annotations


def _normalize_channel_label(name: str) -> str:
    """Normalize EDF channel labels (strip whitespace and MNE duplicate suffixes)."""
    cleaned = name.strip().upper()
    # MNE appends -0, -1 for duplicate EDF labels like T8-P8
    match = re.match(r"^([A-Z0-9]+-[A-Z0-9]+)-\d+$", cleaned)
    if match:
        return match.group(1)
    return cleaned


def is_valid_eeg_channel(name: str) -> bool:
    """Return True if channel is a real EEG channel (not dummy '-', ECG, or VNS)."""
    cleaned = name.strip().upper()
    if not cleaned or cleaned in {".", "-"} or cleaned.startswith("--"):
        return False
    return not any(tok in cleaned for tok in _EXCLUDED_CHANNEL_TOKENS)


def select_common_eeg_channels(
    raw_ch_names: list[str],
    canonical_channels: list[str] = COMMON_BIPOLAR_CHANNELS,
) -> list[tuple[str, str]]:
    """Map raw EDF channels to deterministic canonical bipolar EEG channels.

    Returns a list of (original_channel_name, canonical_channel_name).
    """
    norm_to_orig: dict[str, str] = {}
    for orig in raw_ch_names:
        if not is_valid_eeg_channel(orig):
            continue
        norm = _normalize_channel_label(orig)
        if norm not in norm_to_orig:
            norm_to_orig[norm] = orig

    selected: list[tuple[str, str]] = []
    for canonical in canonical_channels:
        if canonical in norm_to_orig:
            selected.append((norm_to_orig[canonical], canonical))
    return selected


def _overlaps_buffer(
    start_sec: float,
    end_sec: float,
    seizures: list[tuple[int, int]],
    buffer_sec: float,
) -> bool:
    """Return True if [start_sec, end_sec] touches any seizure +/- buffer_sec zone."""
    for s_start, s_end in seizures:
        if end_sec > (s_start - buffer_sec) and start_sec < (s_end + buffer_sec):
            return True
    return False


def _window_seizure_label(
    start_sec: float,
    end_sec: float,
    seizures: list[tuple[int, int]],
) -> int:
    """Return 1 if [start_sec, end_sec] overlaps an annotated seizure by >= 50%."""
    min_overlap = 0.5 * (end_sec - start_sec)
    for s_start, s_end in seizures:
        overlap = min(end_sec, float(s_end)) - max(start_sec, float(s_start))
        if overlap >= min_overlap or (overlap > 0 and (s_end - s_start) < min_overlap):
            return 1
    return 0


def _prepare_edf_picks(edf_path: Path, raw: mne.io.BaseRaw) -> np.ndarray:
    """Validate canonical channels and return ordered MNE channel pick indices."""
    selected = select_common_eeg_channels(raw.ch_names)
    if len(selected) < len(COMMON_BIPOLAR_CHANNELS):
        missing = set(COMMON_BIPOLAR_CHANNELS) - {canon for _, canon in selected}
        raise ValueError(
            f"{edf_path.name} is missing canonical EEG channels: {sorted(missing)}"
        )
    pick_names = [orig for orig, _ in selected]
    return mne.pick_channels(raw.ch_names, include=pick_names, ordered=True)


def _extract_live_clip_from_edf(
    raw: mne.io.BaseRaw,
    picks: np.ndarray,
    fs: float,
    seizures: list[tuple[int, int]],
    edf_name: str,
    log_rms_history: list[np.ndarray],
    max_windows: int = 26,
    baseline_windows: int = BASELINE_WINDOW_COUNT,
    montage: str = "full",
) -> dict[str, np.ndarray]:
    """Extract a raw [N, channels, samples] clip plus preceding warmup log-RMS."""
    s_start, s_end = min(seizures, key=lambda pair: pair[1] - pair[0])
    total_samples = raw.n_times
    total_sec = total_samples / fs
    win_samples = round(WINDOW_SEC * fs)

    sz_duration = float(s_end - s_start)
    if sz_duration <= 32.0:
        clip_start_sec = max(0.0, float(s_start) - 16.0)
        clip_end_sec = min(total_sec, float(s_end) + 16.0)
    else:
        clip_start_sec = max(0.0, float(s_start) - 12.0)
        clip_end_sec = min(total_sec, clip_start_sec + max_windows * WINDOW_SEC)

    # Align clip start to the exact 2-second grid used by continuous feature extraction
    clip_start_idx = min(round(clip_start_sec / WINDOW_SEC), len(log_rms_history))
    aligned_start_sec = clip_start_idx * WINDOW_SEC
    warmup_start_idx = max(0, clip_start_idx - baseline_windows)
    if clip_start_idx > warmup_start_idx:
        warmup_log_rms = np.stack(
            log_rms_history[warmup_start_idx:clip_start_idx], axis=0
        ).astype(np.float32)
    else:
        n_ch = (
            len(SEIZURE_8CH_BIPOLAR_CHANNELS)
            if montage == "8ch"
            else len(picks)
        )
        warmup_log_rms = np.empty((0, n_ch), dtype=np.float32)

    raw_windows: list[np.ndarray] = []
    clip_labels: list[int] = []
    clip_timestamps: list[float] = []

    t = aligned_start_sec
    while t + WINDOW_SEC <= clip_end_sec and len(raw_windows) < max_windows:
        start_idx = round(t * fs)
        stop_idx = start_idx + win_samples
        if stop_idx > total_samples:
            break
        chunk = raw.get_data(picks=picks, start=start_idx, stop=stop_idx)
        if montage == "8ch":
            chunk = derive_chbmit_8ch_bipolar(chunk, COMMON_BIPOLAR_CHANNELS)
        raw_windows.append(chunk.astype(np.float32))
        clip_labels.append(_window_seizure_label(t, t + WINDOW_SEC, seizures))
        clip_timestamps.append(float(t))
        t += WINDOW_SEC

    return {
        "live_clip_X": np.stack(raw_windows, axis=0),
        "live_clip_y": np.array(clip_labels, dtype=np.int64),
        "live_clip_fs": np.array(fs, dtype=np.float64),
        "live_clip_rec": np.array([edf_name] * len(raw_windows)),
        "live_clip_timestamps": np.array(clip_timestamps, dtype=np.float64),
        "live_clip_warmup_log_rms": warmup_log_rms,
    }


def _extract_continuous_features_from_single_edf(
    edf_path: Path,
    seizures: list[tuple[int, int]],
    notch_freq: float | None,
    buffer_sec: float = SEIZURE_BUFFER_SEC,
    baseline_windows: int = BASELINE_WINDOW_COUNT,
    capture_live_clip: bool = False,
    montage: str = "full",
) -> tuple[
    list[np.ndarray],
    list[int],
    list[bool],
    list[float],
    list[str],
    dict[str, np.ndarray] | None,
]:
    """Stream one EDF file, extracting continuous 2s causal baseline-relative features."""
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    try:
        fs = float(raw.info["sfreq"])
        picks = _prepare_edf_picks(edf_path, raw)

        total_samples = raw.n_times
        total_sec = total_samples / fs
        win_samples_native = round(WINDOW_SEC * fs)

        # Fresh causal baseline buffer per EDF recording so baselines never leak across files
        tracker = CausalBaselineTracker(window_size=baseline_windows)
        features: list[np.ndarray] = []
        labels: list[int] = []
        in_buffer: list[bool] = []
        timestamps: list[float] = []
        recording_ids: list[str] = []
        log_rms_history: list[np.ndarray] = []

        t = 0.0
        while t + WINDOW_SEC <= total_sec:
            start_idx = round(t * fs)
            stop_idx = start_idx + win_samples_native
            if stop_idx > total_samples:
                break
            chunk = raw.get_data(picks=picks, start=start_idx, stop=stop_idx)
            if montage == "8ch":
                # Strict time-domain Kirchhoff derivation before any DSP/filtering
                chunk = derive_chbmit_8ch_bipolar(chunk, COMMON_BIPOLAR_CHANNELS)
            processed, filtered = preprocess_window_with_filtered(
                chunk,
                fs=fs,
                target_fs=TARGET_FS,
                notch_freq=notch_freq,
            )
            cur_log_rms = compute_log_rms(filtered)
            rel_log_rms = tracker.update(cur_log_rms)
            if capture_live_clip:
                log_rms_history.append(cur_log_rms.astype(np.float32))

            feat_vec = extract_features(
                processed,
                fs=TARGET_FS,
                precomputed_rel_energy=rel_log_rms,
            )
            features.append(feat_vec.astype(np.float32))
            labels.append(_window_seizure_label(t, t + WINDOW_SEC, seizures))
            in_buffer.append(_overlaps_buffer(t, t + WINDOW_SEC, seizures, buffer_sec))
            timestamps.append(float(t))
            recording_ids.append(edf_path.name)
            t += WINDOW_SEC

        live_clip = None
        if capture_live_clip and seizures:
            live_clip = _extract_live_clip_from_edf(
                raw=raw,
                picks=picks,
                fs=fs,
                seizures=seizures,
                edf_name=edf_path.name,
                log_rms_history=log_rms_history,
                baseline_windows=baseline_windows,
                montage=montage,
            )

        return features, labels, in_buffer, timestamps, recording_ids, live_clip
    finally:
        raw.close()
        del raw
        gc.collect()


def process_subject(
    subject: str,
    raw_dir: Path = RAW_CHBMIT_DIR,
    processed_dir: Path | None = None,
    is_train: bool = True,
    notch_freq: float | None = NOTCH_FREQ,
    include_live_clip: bool | None = None,
    montage: str = "full",
) -> Path:
    """Stream all seizure EDFs for one subject and save compact continuous features (.npz)."""
    subject_dir = Path(raw_dir) / subject
    summary_path = subject_dir / f"{subject}-summary.txt"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing summary file for {subject} at {summary_path}. "
            f"Place raw CHB-MIT files in {Path(raw_dir)} or run scripts/download_chbmit.py."
        )

    annotations = parse_summary_file(summary_path)
    want_clip = (not is_train) if include_live_clip is None else bool(include_live_clip)

    all_features: list[np.ndarray] = []
    all_labels: list[int] = []
    all_in_buffer: list[bool] = []
    all_timestamps: list[float] = []
    all_recordings: list[str] = []
    event_recordings: list[str] = []
    event_starts: list[float] = []
    event_ends: list[float] = []
    live_clip_payload: dict[str, np.ndarray] | None = None

    for edf_name, seizures in sorted(annotations.items()):
        if not seizures:
            continue
        edf_path = subject_dir / edf_name
        if not edf_path.exists():
            continue

        feats, lbls, buf, ts, recs, clip = _extract_continuous_features_from_single_edf(
            edf_path=edf_path,
            seizures=seizures,
            notch_freq=notch_freq,
            buffer_sec=SEIZURE_BUFFER_SEC,
            baseline_windows=BASELINE_WINDOW_COUNT,
            capture_live_clip=want_clip and (live_clip_payload is None),
            montage=montage,
        )
        all_features.extend(feats)
        all_labels.extend(lbls)
        all_in_buffer.extend(buf)
        all_timestamps.extend(ts)
        all_recordings.extend(recs)
        if clip is not None:
            live_clip_payload = clip

        for s_start, s_end in seizures:
            event_recordings.append(edf_name)
            event_starts.append(float(s_start))
            event_ends.append(float(s_end))

    if not all_features:
        raise FileNotFoundError(
            f"No seizure .edf recordings found for {subject} in {subject_dir}. "
            "Run scripts/download_chbmit.py first."
        )

    x_feat = np.stack(all_features, axis=0).astype(np.float32)
    y_data = np.array(all_labels, dtype=np.int64)
    in_buf = np.array(all_in_buffer, dtype=bool)
    non_seizure_hours = (int(np.sum(y_data == 0)) * WINDOW_SEC) / 3600.0
    channel_list = (
        SEIZURE_8CH_BIPOLAR_CHANNELS if montage == "8ch" else COMMON_BIPOLAR_CHANNELS
    )

    payload: dict[str, np.ndarray] = {
        "X_feat": x_feat,
        "y": y_data,
        "in_buffer": in_buf,
        "fs": np.array(TARGET_FS, dtype=np.int64),
        "n_channels": np.array(len(channel_list), dtype=np.int64),
        "montage": np.array(montage),
        "subject": np.array(subject),
        "channels": np.array(channel_list),
        "safe_hours": np.array(non_seizure_hours, dtype=np.float64),
        "is_continuous": np.array(True),
        "recording_ids": np.array(all_recordings),
        "timestamps": np.array(all_timestamps, dtype=np.float64),
        "event_recordings": np.array(event_recordings),
        "event_starts": np.array(event_starts, dtype=np.float64),
        "event_ends": np.array(event_ends, dtype=np.float64),
    }
    if live_clip_payload is not None:
        payload.update(live_clip_payload)

    target_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_seizure_processed_dir(montage)
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{subject}.npz"
    np.savez_compressed(out_path, **payload)
    return out_path


def preprocess_subjects(
    subjects: list[str],
    train_subjects: list[str] | None = None,
    raw_dir: Path = RAW_CHBMIT_DIR,
    processed_dir: Path | None = None,
    notch_freq: float | None = NOTCH_FREQ,
    montage: str = "full",
) -> list[Path]:
    """Stream-preprocess all subjects sequentially into compact continuous .npz files."""
    saved: list[Path] = []
    train_set = set(train_subjects or [])
    for subject in subjects:
        out_path = process_subject(
            subject=subject,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            is_train=subject in train_set,
            notch_freq=notch_freq,
            include_live_clip=(subject == "chb08" or subject not in train_set),
            montage=montage,
        )
        saved.append(out_path)
    return saved


def _derive_events_from_labels(
    y_data: np.ndarray,
    recording_ids: np.ndarray,
    timestamps: np.ndarray,
) -> list[tuple[str, float, float]]:
    """Derive distinct seizure intervals (rec_id, start_sec, end_sec) from contiguous y==1."""
    events: list[tuple[str, float, float]] = []
    n = len(y_data)
    idx = 0
    while idx < n:
        if y_data[idx] == 1:
            rec = str(recording_ids[idx])
            start_t = float(timestamps[idx])
            end_t = start_t + WINDOW_SEC
            idx += 1
            while idx < n and y_data[idx] == 1 and str(recording_ids[idx]) == rec:
                end_t = float(timestamps[idx]) + WINDOW_SEC
                idx += 1
            events.append((rec, start_t, end_t))
        else:
            idx += 1
    return events


def load_processed_subject_details(
    subject: str,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """Load compact continuous features, labels, buffer masks, and live clip if present."""
    npz_path = Path(processed_dir) / f"{subject}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {npz_path}. "
            "Run --preprocess or --generate-sample first."
        )

    with np.load(npz_path, allow_pickle=False) as data:
        y_data = data["y"].astype(np.int64)
        n_windows = len(y_data)

        if "X_feat" in data:
            x_feat = data["X_feat"].astype(np.float64)
        elif "X" in data:
            from src.features import extract_features_batch

            x_raw = data["X"].astype(np.float64)
            x_feat = extract_features_batch(x_raw, fs=TARGET_FS)
        else:
            raise ValueError(f"Missing X_feat or X in {npz_path}.")

        if "in_buffer" in data:
            in_buffer = data["in_buffer"].astype(bool)
        else:
            in_buffer = np.zeros(n_windows, dtype=bool)

        n_channels = (
            int(data["n_channels"])
            if "n_channels" in data
            else len(COMMON_BIPOLAR_CHANNELS)
        )
        recording_ids = (
            data["recording_ids"].astype(str)
            if "recording_ids" in data
            else np.array([subject] * n_windows, dtype=str)
        )
        timestamps = (
            data["timestamps"].astype(np.float64)
            if "timestamps" in data
            else np.arange(n_windows, dtype=np.float64) * WINDOW_SEC
        )
        non_seizure_hours = (
            float(data["safe_hours"])
            if "safe_hours" in data
            else (int(np.sum(y_data == 0)) * WINDOW_SEC) / 3600.0
        )

        if (
            "event_recordings" in data
            and "event_starts" in data
            and "event_ends" in data
        ):
            events = [
                (str(rec), float(start), float(end))
                for rec, start, end in zip(
                    data["event_recordings"],
                    data["event_starts"],
                    data["event_ends"],
                )
            ]
        else:
            events = _derive_events_from_labels(y_data, recording_ids, timestamps)

        live_clip: dict[str, object] | None = None
        if "live_clip_X" in data:
            warmup = (
                data["live_clip_warmup_log_rms"].astype(np.float64)
                if "live_clip_warmup_log_rms" in data
                else None
            )
            live_clip = {
                "X": data["live_clip_X"].astype(np.float64),
                "y": data["live_clip_y"].astype(np.int64),
                "fs": float(data["live_clip_fs"]),
                "recording_ids": data["live_clip_rec"].astype(str),
                "timestamps": data["live_clip_timestamps"].astype(np.float64),
                "warmup_log_rms": warmup,
            }

    return {
        "X_feat": x_feat,
        "y": y_data,
        "in_buffer": in_buffer,
        "n_channels": n_channels,
        "recording_ids": recording_ids,
        "timestamps": timestamps,
        "non_seizure_hours": non_seizure_hours,
        "events": events,
        "live_clip": live_clip,
    }


def sample_training_fold(
    train_subjects: list[str],
    processed_dir: Path = PROCESSED_DIR,
    non_seizure_ratio: int = TRAIN_NON_SEIZURE_RATIO,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load continuous training subjects and subsample 1:N seizure vs non-buffer negatives."""
    if not train_subjects:
        raise ValueError("train_subjects cannot be empty.")

    rng = np.random.default_rng(seed)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    n_channels = len(COMMON_BIPOLAR_CHANNELS)

    for subject in train_subjects:
        details = load_processed_subject_details(subject, processed_dir=processed_dir)
        x_feat: np.ndarray = details["X_feat"]  # type: ignore[assignment]
        y_sub: np.ndarray = details["y"]  # type: ignore[assignment]
        in_buf: np.ndarray = details["in_buffer"]  # type: ignore[assignment]
        n_channels = int(details["n_channels"])  # type: ignore[arg-type]

        pos_idx = np.where(y_sub == 1)[0]
        neg_idx = np.where((y_sub == 0) & (~in_buf))[0]
        if len(neg_idx) == 0:
            neg_idx = np.where(y_sub == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            continue

        n_neg = min(len(pos_idx) * max(1, int(non_seizure_ratio)), len(neg_idx))
        chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)

        x_parts.append(x_feat[pos_idx])
        y_parts.append(np.ones(len(pos_idx), dtype=np.int64))
        x_parts.append(x_feat[chosen_neg])
        y_parts.append(np.zeros(len(chosen_neg), dtype=np.int64))

    if not x_parts:
        raise RuntimeError(
            f"No balanced training samples could be drawn from {train_subjects}."
        )

    x_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    perm = rng.permutation(len(y_train))
    return x_train[perm], y_train[perm], n_channels


def load_processed_split_details(
    subjects: list[str],
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """Load concatenated continuous feature matrices and event metadata across subjects."""
    if not subjects:
        raise ValueError("No subjects specified to load.")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    in_bufs: list[np.ndarray] = []
    rec_ids: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []
    events: list[tuple[str, float, float]] = []
    total_hours = 0.0
    n_channels = len(COMMON_BIPOLAR_CHANNELS)

    for subject in subjects:
        details = load_processed_subject_details(subject, processed_dir=processed_dir)
        xs.append(details["X_feat"])  # type: ignore[arg-type]
        ys.append(details["y"])  # type: ignore[arg-type]
        in_bufs.append(details["in_buffer"])  # type: ignore[arg-type]
        rec_ids.append(details["recording_ids"])  # type: ignore[arg-type]
        timestamps.append(details["timestamps"])  # type: ignore[arg-type]
        events.extend(details["events"])  # type: ignore[arg-type]
        total_hours += float(details["non_seizure_hours"])  # type: ignore[arg-type]
        n_channels = int(details["n_channels"])  # type: ignore[arg-type]

    return {
        "X_feat": np.vstack(xs),
        "y": np.concatenate(ys, axis=0),
        "in_buffer": np.concatenate(in_bufs, axis=0),
        "n_channels": n_channels,
        "recording_ids": np.concatenate(rec_ids, axis=0),
        "timestamps": np.concatenate(timestamps, axis=0),
        "non_seizure_hours": total_hours,
        "events": events,
    }


__all__ = [
    "NATIVE_FS",
    "get_seizure_model_path",
    "get_seizure_processed_dir",
    "is_valid_eeg_channel",
    "load_processed_split_details",
    "load_processed_subject_details",
    "parse_summary_file",
    "preprocess_subjects",
    "process_subject",
    "sample_training_fold",
    "select_common_eeg_channels",
]
