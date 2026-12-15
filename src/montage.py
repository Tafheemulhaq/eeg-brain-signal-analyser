"""Shared 8-channel 10-20 headset montage and exact CHB-MIT Kirchhoff conversions."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from src.config import (
    COMMON_BIPOLAR_CHANNELS,
    HEADSET_8CH_ELECTRODES,
    SEIZURE_8CH_BIPOLAR_CHANNELS,
)

# Exact time-domain Kirchhoff sums mapping CHB-MIT bipolar pairs -> 8-ch seizure bipolar
# Each target channel is a list of (sign, source_bipolar_label) terms.
CHBMIT_8CH_KIRCHHOFF_SPEC: dict[str, tuple[tuple[float, str], ...]] = {
    "F3-C3": ((1.0, "F3-C3"),),
    "F4-C4": ((1.0, "F4-C4"),),
    "C3-O1": ((1.0, "C3-P3"), (1.0, "P3-O1")),
    "C4-O2": ((1.0, "C4-P4"), (1.0, "P4-O2")),
    "T7-O1": ((1.0, "T7-P7"), (1.0, "P7-O1")),
    "T8-O2": ((1.0, "T8-P8"), (1.0, "P8-O2")),
    "F3-T7": ((1.0, "FP1-F7"), (1.0, "F7-T7"), (-1.0, "FP1-F3")),
    "F4-T8": ((1.0, "FP2-F8"), (1.0, "F8-T8"), (-1.0, "FP2-F4")),
}

# Pairs of indices in HEADSET_8CH_ELECTRODES = [F3, F4, C3, C4, T3, T4, O1, O2]
_HEADSET_IDX = {ch: idx for idx, ch in enumerate(HEADSET_8CH_ELECTRODES)}
_LIVE_8CH_BIPOLAR_PAIRS: tuple[tuple[str, int, int], ...] = (
    ("F3-C3", _HEADSET_IDX["F3"], _HEADSET_IDX["C3"]),
    ("F4-C4", _HEADSET_IDX["F4"], _HEADSET_IDX["C4"]),
    ("C3-O1", _HEADSET_IDX["C3"], _HEADSET_IDX["O1"]),
    ("C4-O2", _HEADSET_IDX["C4"], _HEADSET_IDX["O2"]),
    ("T7-O1", _HEADSET_IDX["T3"], _HEADSET_IDX["O1"]),
    ("T8-O2", _HEADSET_IDX["T4"], _HEADSET_IDX["O2"]),
    ("F3-T7", _HEADSET_IDX["F3"], _HEADSET_IDX["T3"]),
    ("F4-T8", _HEADSET_IDX["F4"], _HEADSET_IDX["T4"]),
)

_ALIAS_TO_8CH_REF = {
    "T7": "T3",
    "T8": "T4",
}


def _normalize_bipolar_label(name: str) -> str:
    """Normalize CHB-MIT bipolar channel name (strip whitespace and duplicate -0/-1)."""
    cleaned = name.strip().upper()
    match = re.match(r"^([A-Z0-9]+-[A-Z0-9]+)-\d+$", cleaned)
    if match:
        return match.group(1)
    return cleaned


def _normalize_referential_label(name: str) -> str:
    """Normalize referential 10-20 label and alias T7->T3, T8->T4."""
    cleaned = name.strip().upper()
    cleaned = re.sub(r"^EEG\s+", "", cleaned)
    cleaned = re.sub(r"-(REF|LE|AR|A1|A2|M1|M2|AVG)$", "", cleaned)
    cleaned = cleaned.strip()
    return _ALIAS_TO_8CH_REF.get(cleaned, cleaned)


def derive_chbmit_8ch_bipolar(
    raw_data: np.ndarray,
    ch_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Derive the 8-channel bipolar seizure montage from CHB-MIT recordings via Kirchhoff sums.

    Operates strictly in the time domain BEFORE filtering or feature extraction.
    """
    arr = np.asarray(raw_data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array [channels, samples], got shape {arr.shape}."
        )

    if ch_names is None:
        if arr.shape[0] != len(COMMON_BIPOLAR_CHANNELS):
            raise ValueError(
                f"ch_names is required when channel count != {len(COMMON_BIPOLAR_CHANNELS)} "
                f"(got {arr.shape[0]})."
            )
        source_names = list(COMMON_BIPOLAR_CHANNELS)
    else:
        if len(ch_names) != arr.shape[0]:
            raise ValueError(
                f"ch_names length ({len(ch_names)}) does not match raw_data ({arr.shape[0]})."
            )
        source_names = list(ch_names)

    label_to_idx: dict[str, int] = {}
    for idx, raw_name in enumerate(source_names):
        norm = _normalize_bipolar_label(raw_name)
        if norm not in label_to_idx:
            label_to_idx[norm] = idx

    derived = np.zeros(
        (len(SEIZURE_8CH_BIPOLAR_CHANNELS), arr.shape[1]), dtype=np.float64
    )
    for out_idx, target_name in enumerate(SEIZURE_8CH_BIPOLAR_CHANNELS):
        terms = CHBMIT_8CH_KIRCHHOFF_SPEC[target_name]
        for sign, src_label in terms:
            if src_label not in label_to_idx:
                raise ValueError(
                    f"Missing CHB-MIT source channel '{src_label}' needed for '{target_name}'."
                )
            derived[out_idx] += sign * arr[label_to_idx[src_label]]

    return derived


def referential_8ch_to_seizure_bipolar(raw_8ch: np.ndarray) -> np.ndarray:
    """Convert 8-ch referential headset EEG [F3, F4, C3, C4, T3, T4, O1, O2] to bipolar."""
    arr = np.asarray(raw_8ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(HEADSET_8CH_ELECTRODES):
        raise ValueError(
            f"Expected shape ({len(HEADSET_8CH_ELECTRODES)}, samples) ordered as "
            f"{HEADSET_8CH_ELECTRODES}, got {arr.shape}."
        )

    bipolar = np.empty(
        (len(SEIZURE_8CH_BIPOLAR_CHANNELS), arr.shape[1]), dtype=np.float64
    )
    for out_idx, (_, idx_a, idx_b) in enumerate(_LIVE_8CH_BIPOLAR_PAIRS):
        bipolar[out_idx] = arr[idx_a] - arr[idx_b]
    return bipolar


def select_dementia_8ch_referential(
    raw_data: np.ndarray,
    ch_names: Sequence[str],
) -> np.ndarray:
    """Slice [F3, F4, C3, C4, T3, T4, O1, O2] in canonical order from referential EEG."""
    arr = np.asarray(raw_data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D array [channels, samples], got shape {arr.shape}."
        )
    if len(ch_names) != arr.shape[0]:
        raise ValueError(
            f"ch_names length ({len(ch_names)}) does not match raw_data ({arr.shape[0]})."
        )

    norm_to_idx: dict[str, int] = {}
    for idx, raw_name in enumerate(ch_names):
        norm = _normalize_referential_label(raw_name)
        if norm not in norm_to_idx:
            norm_to_idx[norm] = idx

    selected_indices: list[int] = []
    missing: list[str] = []
    for target in HEADSET_8CH_ELECTRODES:
        if target in norm_to_idx:
            selected_indices.append(norm_to_idx[target])
        else:
            missing.append(target)

    if missing:
        raise ValueError(
            f"Missing 8-channel referential electrode(s): {missing} in {list(ch_names)}"
        )

    return arr[selected_indices].copy()


__all__ = [
    "CHBMIT_8CH_KIRCHHOFF_SPEC",
    "HEADSET_8CH_ELECTRODES",
    "SEIZURE_8CH_BIPOLAR_CHANNELS",
    "derive_chbmit_8ch_bipolar",
    "referential_8ch_to_seizure_bipolar",
    "select_dementia_8ch_referential",
]
