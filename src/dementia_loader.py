"""Streaming EEGLAB .set loader and resting-state feature extractor for on004504."""

from __future__ import annotations

import csv
import gc
import re
from pathlib import Path

import mne
import numpy as np

from src.config import (
    DEMENTIA_8CH_LIVE_CLIPS_PATH,
    DEMENTIA_8CH_PROCESSED_DIR,
    DEMENTIA_BINARY_GROUPS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_LIVE_CLIPS_PATH,
    DEMENTIA_MAX_PTP_UV,
    DEMENTIA_MIN_STD_UV,
    DEMENTIA_MULTICLASS_GROUPS,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_PROCESSED_DIR,
    DEMENTIA_TARGET_FS,
    DEMENTIA_WINDOW_SEC,
    HEADSET_8CH_ELECTRODES,
    RAW_ON004504_DIR,
)
from src.dementia_features import (
    extract_dementia_features,
    get_dementia_feature_names,
    is_clean_dementia_window,
    preprocess_dementia_window,
)
from src.montage import select_dementia_8ch_referential
from src.preprocess import resample_window


def get_dementia_processed_dir(montage: str = "full") -> Path:
    """Return processed directory for 'full' (19-ch) or '8ch' dementia montage."""
    if montage == "8ch":
        return DEMENTIA_8CH_PROCESSED_DIR
    if montage == "full":
        return DEMENTIA_PROCESSED_DIR
    raise ValueError(f"Unsupported montage '{montage}'. Choose 'full' or '8ch'.")


def get_dementia_live_clips_path(montage: str = "full") -> Path:
    """Return live_clips.npz path for 'full' or '8ch' dementia montage."""
    if montage == "8ch":
        return DEMENTIA_8CH_LIVE_CLIPS_PATH
    if montage == "full":
        return DEMENTIA_LIVE_CLIPS_PATH
    raise ValueError(f"Unsupported montage '{montage}'. Choose 'full' or '8ch'.")

_ALIAS_TO_10_20 = {
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
}


def _normalize_10_20_label(name: str) -> str:
    """Normalize EEG channel label to canonical uppercase 10-20 form."""
    cleaned = name.strip().upper()
    cleaned = re.sub(r"^EEG\s+", "", cleaned)
    cleaned = re.sub(r"-(REF|LE|AR|A1|A2|M1|M2|AVG)$", "", cleaned)
    cleaned = cleaned.strip()
    return _ALIAS_TO_10_20.get(cleaned, cleaned)


def select_dementia_eeg_channels(
    raw_ch_names: list[str],
    canonical_channels: list[str] = DEMENTIA_CHANNELS_10_20,
) -> list[tuple[str, str]]:
    """Select the 19 canonical 10-20 scalp EEG channels in fixed deterministic order."""
    norm_to_orig: dict[str, str] = {}
    for orig in raw_ch_names:
        norm = _normalize_10_20_label(orig)
        if norm not in norm_to_orig:
            norm_to_orig[norm] = orig

    selected: list[tuple[str, str]] = []
    for canon in canonical_channels:
        if canon in norm_to_orig:
            selected.append((norm_to_orig[canon], canon))
    return selected


def _read_participants_metadata(
    raw_dir: Path,
    allowed_groups: set[str] | None = None,
) -> list[dict[str, str]]:
    """Read participants.tsv from raw_dir."""
    tsv_path = Path(raw_dir) / "participants.tsv"
    if not tsv_path.exists():
        raise FileNotFoundError(
            f"Missing participants.tsv at {tsv_path}. "
            "Run scripts/download_dementia.py first."
        )

    rows: list[dict[str, str]] = []
    with tsv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pid = (row.get("participant_id") or "").strip()
            group = (row.get("Group") or "").strip().upper()
            if not pid or not group:
                continue
            if allowed_groups is not None and group not in allowed_groups:
                continue
            rows.append(
                {
                    "participant_id": pid,
                    "Group": group,
                    "Age": (row.get("Age") or "").strip(),
                    "Gender": (row.get("Gender") or "").strip(),
                    "MMSE": (row.get("MMSE") or "").strip(),
                }
            )
    return rows


def _parse_mmse(raw_value: str) -> float:
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return float("nan")


def process_dementia_subject(
    subject_id: str,
    group: str,
    mmse: float,
    set_path: Path,
    processed_dir: Path | None = None,
    notch_freq: float | None = DEMENTIA_NOTCH_FREQ,
    capture_clip_windows: int = 0,
    montage: str = "full",
) -> tuple[Path, np.ndarray | None]:
    """Stream one EEGLAB .set recording, extract resting features, and free RAM."""
    canonical_channels = (
        list(HEADSET_8CH_ELECTRODES)
        if montage == "8ch"
        else list(DEMENTIA_CHANNELS_10_20)
    )
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    try:
        fs = float(raw.info["sfreq"])
        if montage == "8ch":
            raw_all_uv = raw.get_data() * 1e6
            data_uv = select_dementia_8ch_referential(raw_all_uv, raw.ch_names)
            del raw_all_uv
        else:
            selected = select_dementia_eeg_channels(
                raw.ch_names, canonical_channels=canonical_channels
            )
            if len(selected) < len(canonical_channels):
                missing = set(canonical_channels) - {c for _, c in selected}
                raise ValueError(
                    f"{set_path.name} missing 10-20 channels: {sorted(missing)}"
                )
            pick_names = [orig for orig, _ in selected]
            picks = mne.pick_channels(raw.ch_names, include=pick_names, ordered=True)
            data_uv = raw.get_data(picks=picks) * 1e6
    finally:
        raw.close()
        del raw
        gc.collect()

    total_samples = data_uv.shape[1]
    win_samples_native = round(DEMENTIA_WINDOW_SEC * fs)
    n_total_windows = total_samples // win_samples_native
    if n_total_windows == 0:
        raise RuntimeError(f"{set_path.name} is shorter than {DEMENTIA_WINDOW_SEC}s.")

    feats: list[np.ndarray] = []
    raw_clips_256: list[np.ndarray] = []
    fallback_candidates: list[tuple[float, np.ndarray, np.ndarray]] = []

    for w_idx in range(n_total_windows):
        start = w_idx * win_samples_native
        stop = start + win_samples_native
        chunk_uv = data_uv[:, start:stop]

        filtered = preprocess_dementia_window(
            chunk_uv,
            fs=fs,
            target_fs=DEMENTIA_TARGET_FS,
            notch_freq=notch_freq,
        )
        ptp_max = float(np.max(np.ptp(filtered, axis=-1)))
        is_clean = is_clean_dementia_window(
            filtered,
            max_ptp_uv=DEMENTIA_MAX_PTP_UV,
            min_std_uv=DEMENTIA_MIN_STD_UV,
        )
        if is_clean:
            feats.append(
                extract_dementia_features(
                    filtered,
                    fs=DEMENTIA_TARGET_FS,
                    ch_names=canonical_channels,
                ).astype(np.float32)
            )
            if capture_clip_windows > 0 and len(raw_clips_256) < capture_clip_windows:
                raw_256 = resample_window(
                    chunk_uv, orig_fs=fs, target_fs=DEMENTIA_TARGET_FS
                )
                raw_clips_256.append(raw_256.astype(np.float32))
        else:
            fallback_candidates.append((ptp_max, filtered, chunk_uv))

    del data_uv
    gc.collect()

    if not feats:
        fallback_candidates.sort(key=lambda item: item[0])
        for _, filtered, chunk_uv in fallback_candidates[: min(15, len(fallback_candidates))]:
            feats.append(
                extract_dementia_features(
                    filtered,
                    fs=DEMENTIA_TARGET_FS,
                    ch_names=canonical_channels,
                ).astype(np.float32)
            )
            if capture_clip_windows > 0 and len(raw_clips_256) < capture_clip_windows:
                raw_256 = resample_window(
                    chunk_uv, orig_fs=fs, target_fs=DEMENTIA_TARGET_FS
                )
                raw_clips_256.append(raw_256.astype(np.float32))

    x_feat = np.stack(feats, axis=0).astype(np.float32)
    label_val = DEMENTIA_MULTICLASS_GROUPS.get(group, -1)
    feature_names = get_dementia_feature_names(
        len(canonical_channels), ch_names=canonical_channels
    )

    target_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{subject_id}.npz"
    np.savez_compressed(
        out_path,
        X_feat=x_feat,
        label=np.array(label_val, dtype=np.int64),
        group=np.array(group),
        mmse=np.array(mmse, dtype=np.float64),
        subject_id=np.array(subject_id),
        montage=np.array(montage),
        ch_names=np.array(canonical_channels),
        feature_names=np.array(feature_names),
        n_total_windows=np.array(n_total_windows, dtype=np.int64),
        n_kept_windows=np.array(len(feats), dtype=np.int64),
    )

    clip_arr = (
        np.stack(raw_clips_256, axis=0).astype(np.float32)
        if raw_clips_256
        else None
    )
    print(
        f"  [preprocess:{montage}] {subject_id} (Group={group}, MMSE={mmse:.0f}): "
        f"kept {len(feats)}/{n_total_windows} clean 4s windows"
    )
    return out_path, clip_arr


def preprocess_dementia_subjects(
    raw_dir: Path = RAW_ON004504_DIR,
    processed_dir: Path | None = None,
    mode: str = "binary",
    limit: int | None = None,
    notch_freq: float | None = DEMENTIA_NOTCH_FREQ,
    live_clips_path: Path | None = None,
    montage: str = "full",
) -> list[Path]:
    """Stream-preprocess downloaded .set recordings into processed dementia dir."""
    allowed = {"A", "C"} if mode == "binary" else {"A", "F", "C"}
    participants = _read_participants_metadata(raw_dir, allowed_groups=allowed)

    available: list[tuple[dict[str, str], Path]] = []
    for row in participants:
        pid = row["participant_id"]
        set_path = Path(raw_dir) / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
        if set_path.exists():
            available.append((row, set_path))

    if limit is not None:
        available = available[: max(0, int(limit))]

    if not available:
        raise FileNotFoundError(
            f"No .set recordings found in {raw_dir}. "
            "Run main.py --task dementia --download first."
        )

    target_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    target_clips = (
        Path(live_clips_path)
        if live_clips_path is not None
        else get_dementia_live_clips_path(montage)
    )

    cn_clip_pid = next(
        (r["participant_id"] for r, _ in reversed(available) if r["Group"] == "C"),
        None,
    )
    ad_clip_pid = next(
        (r["participant_id"] for r, _ in reversed(available) if r["Group"] == "A"),
        None,
    )
    ftd_clip_pid = next(
        (r["participant_id"] for r, _ in reversed(available) if r["Group"] == "F"),
        None,
    )
    clip_targets = {pid for pid in (cn_clip_pid, ad_clip_pid, ftd_clip_pid) if pid}

    saved_paths: list[Path] = []
    cn_clip: np.ndarray | None = None
    ad_clip: np.ndarray | None = None
    ftd_clip: np.ndarray | None = None

    for row, set_path in available:
        pid = row["participant_id"]
        group = row["Group"]
        mmse = _parse_mmse(row["MMSE"])
        want_clip = 30 if pid in clip_targets else 0
        out_path, clip_arr = process_dementia_subject(
            subject_id=pid,
            group=group,
            mmse=mmse,
            set_path=set_path,
            processed_dir=target_dir,
            notch_freq=notch_freq,
            capture_clip_windows=want_clip,
            montage=montage,
        )
        saved_paths.append(out_path)
        if pid == cn_clip_pid and clip_arr is not None:
            cn_clip = clip_arr
        if pid == ad_clip_pid and clip_arr is not None:
            ad_clip = clip_arr
        if pid == ftd_clip_pid and clip_arr is not None:
            ftd_clip = clip_arr

    canonical_channels = (
        list(HEADSET_8CH_ELECTRODES)
        if montage == "8ch"
        else list(DEMENTIA_CHANNELS_10_20)
    )
    if cn_clip is not None or ad_clip is not None or ftd_clip is not None:
        target_clips.parent.mkdir(parents=True, exist_ok=True)
        clip_payload: dict[str, np.ndarray] = {
            "fs": np.array(DEMENTIA_TARGET_FS, dtype=np.float64),
            "ch_names": np.array(canonical_channels),
            "montage": np.array(montage),
        }
        if cn_clip is not None:
            clip_payload["cn_X"] = cn_clip
            clip_payload["cn_subject_id"] = np.array(cn_clip_pid or "sub-cn")
        if ad_clip is not None:
            clip_payload["ad_X"] = ad_clip
            clip_payload["ad_subject_id"] = np.array(ad_clip_pid or "sub-ad")
        if ftd_clip is not None:
            clip_payload["ftd_X"] = ftd_clip
            clip_payload["ftd_subject_id"] = np.array(ftd_clip_pid or "sub-ftd")
        np.savez_compressed(target_clips, **clip_payload)

    return saved_paths


def load_dementia_dataset(
    processed_dir: Path = DEMENTIA_PROCESSED_DIR,
    mode: str = "binary",
) -> dict[str, object]:
    """Load processed per-subject resting-state feature matrices for training/CV."""
    if mode not in {"binary", "multiclass"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'binary' or 'multiclass'.")

    group_map = DEMENTIA_BINARY_GROUPS if mode == "binary" else DEMENTIA_MULTICLASS_GROUPS
    class_names = ["CN", "AD"] if mode == "binary" else ["CN", "AD", "FTD"]

    processed_dir = Path(processed_dir)
    npz_files = sorted(processed_dir.glob("sub-*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No processed subject files in {processed_dir}. "
            "Run --task dementia --preprocess first."
        )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    subject_ids: list[str] = []
    subject_labels: list[int] = []
    subject_groups: list[str] = []
    subject_mmse: list[float] = []
    ch_names = list(DEMENTIA_CHANNELS_10_20)
    feature_names: list[str] | None = None

    for npz_path in npz_files:
        with np.load(npz_path, allow_pickle=False) as data:
            grp = str(data["group"]).strip().upper()
            if grp not in group_map:
                continue
            label = int(group_map[grp])
            x_sub = data["X_feat"].astype(np.float64)
            sid = str(data["subject_id"])
            mmse = float(data["mmse"]) if "mmse" in data else float("nan")
            if "ch_names" in data:
                ch_names = [str(c) for c in data["ch_names"]]
            if "feature_names" in data and feature_names is None:
                feature_names = [str(f) for f in data["feature_names"]]

        n_win = len(x_sub)
        xs.append(x_sub)
        ys.append(np.full(n_win, label, dtype=np.int64))
        groups.append(np.array([sid] * n_win, dtype=str))
        subject_ids.append(sid)
        subject_labels.append(label)
        subject_groups.append(grp)
        subject_mmse.append(mmse)

    if not xs:
        raise RuntimeError(f"No subjects matching mode='{mode}' found in {processed_dir}.")

    if feature_names is None:
        feature_names = get_dementia_feature_names(len(ch_names), ch_names=ch_names)

    return {
        "X_feat": np.vstack(xs),
        "y": np.concatenate(ys),
        "groups": np.concatenate(groups),
        "subject_ids": subject_ids,
        "subject_labels": np.array(subject_labels, dtype=np.int64),
        "subject_groups": subject_groups,
        "subject_mmse": np.array(subject_mmse, dtype=np.float64),
        "ch_names": ch_names,
        "feature_names": feature_names,
        "class_names": class_names,
        "mode": mode,
    }
