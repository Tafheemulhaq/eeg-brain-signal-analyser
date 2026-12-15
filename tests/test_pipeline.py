"""Fast pytest smoke tests for the EEG seizure screening pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.generate_sample_data import (
    generate_sample_dataset,
    generate_synthetic_window,
)
from src.config import (
    COMMON_BIPOLAR_CHANNELS,
    EEG_BANDS,
    NATIVE_FS,
    TARGET_FS,
    THRESHOLD_SWEEP,
    TRAIN_NON_SEIZURE_RATIO,
    WINDOW_SAMPLES,
)
from src.data_loader import (
    load_processed_subject_details,
    parse_summary_file,
    sample_training_fold,
    select_common_eeg_channels,
)
from src.features import (
    CausalBaselineTracker,
    compute_log_rms,
    extract_features,
    get_feature_names,
)
from src.inference import (
    StreamingSeizureDetector,
    TemporalSmoother,
    predict_window,
    smooth_probabilities,
)
from src.model import (
    compute_event_metrics,
    evaluate_model,
    run_loso_cv,
    select_best_threshold,
    train_model,
)
from src.preprocess import preprocess_window, preprocess_window_with_filtered


def test_preprocess_window_shapes_and_normalization() -> None:
    raw = generate_synthetic_window(
        is_seizure=False,
        n_channels=len(COMMON_BIPOLAR_CHANNELS),
        fs=NATIVE_FS,
        seed=7,
    )
    processed = preprocess_window(raw, fs=NATIVE_FS, target_fs=TARGET_FS, notch_freq=60.0)

    assert processed.shape == (len(COMMON_BIPOLAR_CHANNELS), WINDOW_SAMPLES)
    assert np.all(np.isfinite(processed))
    assert np.allclose(np.mean(processed, axis=-1), 0.0, atol=1e-6)
    assert np.allclose(np.std(processed, axis=-1), 1.0, atol=1e-6)

    raw_250 = generate_synthetic_window(
        is_seizure=False,
        n_channels=len(COMMON_BIPOLAR_CHANNELS),
        fs=250.0,
        seed=8,
    )
    processed_50 = preprocess_window(raw_250, fs=250.0, target_fs=TARGET_FS, notch_freq=50.0)
    assert processed_50.shape == (len(COMMON_BIPOLAR_CHANNELS), WINDOW_SAMPLES)
    assert np.all(np.isfinite(processed_50))


def test_extract_features_and_voltage_invariance() -> None:
    n_ch = len(COMMON_BIPOLAR_CHANNELS)
    per_ch_zscored = len(EEG_BANDS) * 2 + 3
    expected_len = n_ch * (per_ch_zscored + 1)
    assert len(get_feature_names(n_ch)) == expected_len

    # Simulate a recording of 10 resting windows followed by 4 higher-energy seizure windows
    base_windows = [
        generate_synthetic_window(is_seizure=(idx >= 10), fs=NATIVE_FS, seed=200 + idx)
        for idx in range(14)
    ]

    def _run_stream(scale: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        tracker = CausalBaselineTracker(window_size=150)
        rel_list: list[np.ndarray] = []
        feat_list: list[np.ndarray] = []
        for win in base_windows:
            processed, filtered = preprocess_window_with_filtered(
                win * scale, fs=NATIVE_FS, target_fs=TARGET_FS
            )
            rel = tracker.update(compute_log_rms(filtered))
            feats = extract_features(
                processed, fs=TARGET_FS, precomputed_rel_energy=rel
            )
            rel_list.append(rel)
            feat_list.append(feats)
        return rel_list, feat_list

    rel_1x, feats_1x = _run_stream(1.0)
    rel_03x, feats_03x = _run_stream(0.3)
    rel_3x, feats_3x = _run_stream(3.0)

    # Window t=0 starts with rel_log_rms == 0.0
    assert np.allclose(rel_1x[0], 0.0)
    assert feats_1x[0].shape == (expected_len,)
    assert np.all(np.isfinite(feats_1x[-1]))
    assert np.all(feats_1x[-1][: n_ch * per_ch_zscored] >= 0.0)

    # Scaling a recording by 0.3x or 3.0x produces identical rel_log_rms & features
    for idx in range(1, len(base_windows)):
        assert np.allclose(rel_03x[idx], rel_1x[idx], atol=1e-5)
        assert np.allclose(rel_3x[idx], rel_1x[idx], atol=1e-5)
        assert np.allclose(feats_03x[idx], feats_1x[idx], atol=1e-5)
        assert np.allclose(feats_3x[idx], feats_1x[idx], atol=1e-5)

    # Higher-amplitude seizure window has strictly positive rel_log_rms vs resting baseline
    assert np.mean(rel_1x[-1]) > 0.1


def test_summary_parser_and_channel_cleaner(tmp_path: Path) -> None:
    summary = tmp_path / "chb01-summary.txt"
    summary.write_text(
        "File Name: chb01_03.edf\n"
        "Number of Seizures in File: 1\n"
        "Seizure Start Time: 2996 seconds\n"
        "Seizure End Time: 3036 seconds\n"
        "File Name: chb01_04.edf\n"
        "Number of Seizures in File: 1\n"
        "Seizure 1 Start Time: 1467 seconds\n"
        "Seizure 1 End Time: 1494 seconds\n",
        encoding="utf-8",
    )
    parsed = parse_summary_file(summary)
    assert parsed["chb01_03.edf"] == [(2996, 3036)]
    assert parsed["chb01_04.edf"] == [(1467, 1494)]

    noisy_channels = ["-", "ECG1-ECG2", "VNS", *COMMON_BIPOLAR_CHANNELS, "T8-P8-0", "--1"]
    selected = select_common_eeg_channels(noisy_channels)
    assert [canon for _, canon in selected] == COMMON_BIPOLAR_CHANNELS


def test_temporal_smoother_and_threshold_recommender() -> None:
    smoother = TemporalSmoother(
        window_size=5,
        threshold=0.65,
        inconclusive_low=0.40,
        min_consecutive=4,
    )
    probs = [0.95, 0.95, 0.05, 0.05, 0.95, 0.95, 0.95, 0.05, 0.05]
    states = [smoother.update(p)["state"] for p in probs]
    assert "Seizure" not in states

    smoother.reset()
    sustained = [0.05, 0.05, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]
    sustained_states = [smoother.update(p)["state"] for p in sustained]
    assert sustained_states[-1] == "Seizure"

    raw = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    recs = np.array(["rec1", "rec1", "rec2", "rec2"])
    smoothed = smooth_probabilities(raw, recording_ids=recs, window_size=5)
    assert np.isclose(smoothed[2], 1.0)
    assert np.isclose(smoothed[3], 0.5)

    preds = np.zeros(40, dtype=np.int64)
    preds[1:3] = 1
    preds[7:9] = 1
    preds[29:31] = 1
    preds[35:38] = 1
    rec_ids = np.array(["rec1"] * len(preds))
    timestamps = np.arange(len(preds), dtype=np.float64) * 2.0
    ev_metrics = compute_event_metrics(
        preds=preds,
        recording_ids=rec_ids,
        timestamps=timestamps,
        events=[("rec1", 70.0, 76.0)],
        non_seizure_hours=1.0,
        refractory_sec=30.0,
    )
    assert ev_metrics["detected_seizures"] == 1
    assert ev_metrics["total_seizures"] == 1
    assert ev_metrics["false_alarm_events"] == 2
    assert np.isclose(ev_metrics["smoothed_false_alarms_per_hour"], 2.0)

    sweep = [
        {"threshold": 0.50, "event_sensitivity": 1.0, "smoothed_false_alarms_per_hour": 1.0, "window_sensitivity": 0.90},
        {"threshold": 0.60, "event_sensitivity": 1.0, "smoothed_false_alarms_per_hour": 0.0, "window_sensitivity": 0.85},
        {"threshold": 0.70, "event_sensitivity": 1.0, "smoothed_false_alarms_per_hour": 0.0, "window_sensitivity": 0.80},
        {"threshold": 0.95, "event_sensitivity": 1.0, "smoothed_false_alarms_per_hour": 0.0, "window_sensitivity": 0.50},
    ]
    assert np.isclose(select_best_threshold(sweep), 0.65)


def test_train_evaluate_loso_and_streaming_inference(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    model_path = tmp_path / "seizure_rf.joblib"
    generate_sample_dataset(
        subjects=["chb01", "chb02", "chb08"],
        processed_dir=processed_dir,
        windows_per_class=10,
        seed=42,
    )

    _, y_sampled, _ = sample_training_fold(
        train_subjects=["chb01"],
        processed_dir=processed_dir,
        non_seizure_ratio=TRAIN_NON_SEIZURE_RATIO,
    )
    assert int(np.sum(y_sampled == 1)) == 10
    assert int(np.sum(y_sampled == 0)) <= 10 * TRAIN_NON_SEIZURE_RATIO
    assert int(np.sum(y_sampled == 0)) > 10

    bundle = train_model(
        train_subjects=["chb01", "chb02"],
        processed_dir=processed_dir,
        model_path=model_path,
        n_estimators=25,
    )
    assert model_path.exists()
    assert np.isclose(bundle["recommended_threshold"], 0.65)

    metrics = evaluate_model(
        test_subjects=["chb08"],
        processed_dir=processed_dir,
        model_path=model_path,
    )
    assert 0.0 <= metrics["sensitivity"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["event_sensitivity"] <= 1.0
    assert metrics["smoothed_false_alarms_per_hour"] >= 0.0
    assert len(metrics["sweep_results"]) == len(THRESHOLD_SWEEP)
    assert metrics["best_sweep_threshold"] <= 0.75

    loso = run_loso_cv(
        subjects=["chb01", "chb02", "chb08"],
        processed_dir=processed_dir,
        n_estimators=20,
    )
    assert len(loso["folds"]) == 3
    assert loso["total_seizures"] == 3
    assert 0.0 <= loso["pooled_event_sensitivity"] <= 1.0

    # Standalone single-window call (no baseline history) succeeds gracefully
    chb08_details = load_processed_subject_details("chb08", processed_dir=processed_dir)
    live_clip = chb08_details["live_clip"]
    assert live_clip is not None
    raw_clip: np.ndarray = live_clip["X"]  # type: ignore[assignment]
    res = predict_window(raw_clip[0], fs=float(live_clip["fs"]), model_bundle=bundle)  # type: ignore[arg-type]
    assert res["label"] in {"Seizure", "Non-Seizure", "Inconclusive"}
    assert 0.0 <= res["probability"] <= 1.0

    # StreamingSeizureDetector seeded with warmup_log_rms works end-to-end
    detector = StreamingSeizureDetector(model_bundle=bundle)
    warmup: np.ndarray | None = live_clip["warmup_log_rms"]  # type: ignore[assignment]
    assert warmup is not None and len(warmup) > 0
    detector.seed_baseline(warmup)
    stream_res = detector.process_window(raw_clip[0], fs=float(live_clip["fs"]))  # type: ignore[arg-type]
    assert stream_res["state"] in {"Normal", "Inconclusive", "Seizure"}
    assert 0.0 <= stream_res["smoothed_probability"] <= 1.0

    inc_res = predict_window(
        raw_clip[0],
        fs=NATIVE_FS,
        model_bundle=bundle,
        inconclusive_low=0.0,
        inconclusive_high=1.0,
    )
    assert inc_res["label"] == "Inconclusive"
    assert inc_res["is_seizure"] is None

    with pytest.raises(ValueError):
        preprocess_window(np.zeros((500,), dtype=np.float64))
