"""Fast synthetic pytest suite for the resting-state dementia EEG pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.download_dementia import parse_participants_tsv
from scripts.generate_sample_data import generate_synthetic_dementia_window
from src.config import (
    DEMENTIA_BANDS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_MULTICLASS_GROUPS,
    DEMENTIA_NATIVE_FS,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_TARGET_FS,
    DEMENTIA_WINDOW_SAMPLES,
    DEMENTIA_WINDOW_SEC,
)
from src.dementia_features import (
    extract_dementia_features,
    get_dementia_feature_names,
    is_clean_dementia_window,
    preprocess_dementia_window,
)
from src.dementia_inference import predict_dementia_window
from src.dementia_loader import select_dementia_eeg_channels
from src.dementia_model import (
    evaluate_dementia_model,
    run_dementia_cv,
    train_dementia_model,
)


def _create_synthetic_dementia_npz_dir(
    processed_dir: Path,
    groups_counts: dict[str, int],
    windows_per_subject: int = 8,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    subj_counter = 1
    for grp, count in groups_counts.items():
        for _ in range(count):
            sid = f"sub-{subj_counter:03d}"
            subj_counter += 1
            feats = []
            for w_idx in range(windows_per_subject):
                raw_500 = generate_synthetic_dementia_window(
                    group=grp,
                    fs=DEMENTIA_NATIVE_FS,
                    duration_sec=DEMENTIA_WINDOW_SEC,
                    seed=subj_counter * 100 + w_idx,
                )
                filtered = preprocess_dementia_window(
                    raw_500,
                    fs=DEMENTIA_NATIVE_FS,
                    target_fs=DEMENTIA_TARGET_FS,
                    notch_freq=DEMENTIA_NOTCH_FREQ,
                )
                feats.append(
                    extract_dementia_features(filtered, fs=DEMENTIA_TARGET_FS).astype(
                        np.float32
                    )
                )

            np.savez_compressed(
                processed_dir / f"{sid}.npz",
                X_feat=np.stack(feats, axis=0),
                label=np.array(DEMENTIA_MULTICLASS_GROUPS[grp], dtype=np.int64),
                group=np.array(grp),
                mmse=np.array(18.0 if grp == "A" else 29.0, dtype=np.float64),
                subject_id=np.array(sid),
                ch_names=np.array(DEMENTIA_CHANNELS_10_20),
                n_total_windows=np.array(windows_per_subject, dtype=np.int64),
                n_kept_windows=np.array(windows_per_subject, dtype=np.int64),
            )


def test_dementia_resample_filter_artifact_gate_and_features() -> None:
    raw_cn_500 = generate_synthetic_dementia_window(
        group="C",
        n_channels=len(DEMENTIA_CHANNELS_10_20),
        fs=DEMENTIA_NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=10,
    )
    filtered_cn = preprocess_dementia_window(
        raw_cn_500,
        fs=DEMENTIA_NATIVE_FS,
        target_fs=DEMENTIA_TARGET_FS,
        notch_freq=DEMENTIA_NOTCH_FREQ,
    )
    assert filtered_cn.shape == (len(DEMENTIA_CHANNELS_10_20), DEMENTIA_WINDOW_SAMPLES)
    assert np.all(np.isfinite(filtered_cn))
    assert is_clean_dementia_window(filtered_cn)

    # Artifact rejection for >250 uV spike and flatline
    assert not is_clean_dementia_window(filtered_cn * 20.0)
    assert not is_clean_dementia_window(np.zeros_like(filtered_cn))

    feats_cn = extract_dementia_features(filtered_cn, fs=DEMENTIA_TARGET_FS)
    expected_len = len(DEMENTIA_CHANNELS_10_20) * (len(DEMENTIA_BANDS) + 9)
    assert feats_cn.shape == (expected_len,)
    assert len(get_dementia_feature_names(len(DEMENTIA_CHANNELS_10_20))) == expected_len
    assert np.all(np.isfinite(feats_cn))

    # Compare slowing ratios: AD-like theta/delta > CN-like alpha-dominant
    raw_ad_500 = generate_synthetic_dementia_window(
        group="A",
        n_channels=len(DEMENTIA_CHANNELS_10_20),
        fs=DEMENTIA_NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=11,
    )
    filtered_ad = preprocess_dementia_window(raw_ad_500, fs=DEMENTIA_NATIVE_FS)
    feats_ad = extract_dementia_features(filtered_ad, fs=DEMENTIA_TARGET_FS)

    # First channel feature indices: 5=theta/alpha, 6=delta/alpha, 7=slow/fast
    assert feats_ad[5] > feats_cn[5]
    assert feats_ad[6] > feats_cn[6]
    assert feats_ad[7] > feats_cn[7]


def test_dementia_channel_mapping_and_participants_parser(tmp_path: Path) -> None:
    modern_names = [
        "EEG Fp1-REF",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "O1",
        "O2",
        "EOG1",
    ]
    selected = select_dementia_eeg_channels(modern_names)
    assert [canon for _, canon in selected] == DEMENTIA_CHANNELS_10_20

    tsv = tmp_path / "participants.tsv"
    tsv.write_text(
        "participant_id\tGender\tAge\tGroup\tMMSE\n"
        "sub-001\tF\t57\tA\t16\n"
        "sub-037\tM\t67\tC\t30\n"
        "sub-066\tM\t62\tF\t24\n",
        encoding="utf-8",
    )
    binary_rows = parse_participants_tsv(tsv, mode="binary")
    assert [r["participant_id"] for r in binary_rows] == ["sub-001", "sub-037"]
    multi_rows = parse_participants_tsv(tsv, mode="multiclass")
    assert [r["participant_id"] for r in multi_rows] == ["sub-001", "sub-037", "sub-066"]


def test_dementia_group_cv_train_eval_and_predict_window(tmp_path: Path) -> None:
    processed_dir = tmp_path / "dementia_processed"
    model_path = tmp_path / "dementia_rf.joblib"
    _create_synthetic_dementia_npz_dir(
        processed_dir=processed_dir,
        groups_counts={"C": 6, "A": 6, "F": 4},
        windows_per_subject=6,
    )

    cv_metrics = run_dementia_cv(
        processed_dir=processed_dir,
        mode="binary",
        n_splits=3,
        n_estimators=25,
    )
    assert cv_metrics["n_subjects"] == 12
    assert cv_metrics["subject_roc_auc"] >= 0.9
    assert cv_metrics["confusion_matrix"].shape == (2, 2)

    multi_cv = run_dementia_cv(
        processed_dir=processed_dir,
        mode="multiclass",
        n_splits=3,
        n_estimators=25,
    )
    assert multi_cv["n_subjects"] == 16
    assert multi_cv["confusion_matrix"].shape == (3, 3)

    bundle = train_dementia_model(
        processed_dir=processed_dir,
        model_path=model_path,
        mode="binary",
        n_estimators=25,
    )
    assert model_path.exists()
    assert set(bundle["train_subject_ids"]).isdisjoint(set(bundle["test_subject_ids"]))

    eval_metrics = evaluate_dementia_model(
        processed_dir=processed_dir,
        model_path=model_path,
    )
    assert eval_metrics["n_subjects"] == len(bundle["test_subject_ids"])
    assert 0.0 <= eval_metrics["subject_balanced_accuracy"] <= 1.0

    # End-to-end single-window prediction on 256 Hz raw synthetic waveforms
    raw_cn = generate_synthetic_dementia_window("C", fs=DEMENTIA_TARGET_FS, seed=71)
    raw_ad = generate_synthetic_dementia_window("A", fs=DEMENTIA_TARGET_FS, seed=72)
    res_cn = predict_dementia_window(raw_cn, fs=DEMENTIA_TARGET_FS, model_bundle=bundle)
    res_ad = predict_dementia_window(raw_ad, fs=DEMENTIA_TARGET_FS, model_bundle=bundle)

    assert res_cn["label"] in {"Healthy", "Inconclusive", "AD Risk"}
    assert res_ad["label"] in {"Healthy", "Inconclusive", "AD Risk"}
    assert res_ad["ad_probability"] > res_cn["ad_probability"]
