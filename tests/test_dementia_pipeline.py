"""Fast synthetic pytest suite for the resting-state dementia EEG pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.download_dementia import parse_participants_tsv
from scripts.generate_sample_data import generate_synthetic_dementia_window
from src.config import (
    DEMENTIA_ASYMMETRY_PAIRS,
    DEMENTIA_BANDS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_MULTICLASS_GROUPS,
    DEMENTIA_NATIVE_FS,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_REGIONS,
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
    compare_dementia_models,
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
    feature_names = get_dementia_feature_names(
        len(DEMENTIA_CHANNELS_10_20), ch_names=DEMENTIA_CHANNELS_10_20
    )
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
                    extract_dementia_features(
                        filtered,
                        fs=DEMENTIA_TARGET_FS,
                        ch_names=DEMENTIA_CHANNELS_10_20,
                    ).astype(np.float32)
                )

            np.savez_compressed(
                processed_dir / f"{sid}.npz",
                X_feat=np.stack(feats, axis=0),
                label=np.array(DEMENTIA_MULTICLASS_GROUPS[grp], dtype=np.int64),
                group=np.array(grp),
                mmse=np.array(18.0 if grp == "A" else 29.0, dtype=np.float64),
                subject_id=np.array(sid),
                ch_names=np.array(DEMENTIA_CHANNELS_10_20),
                feature_names=np.array(feature_names),
                n_total_windows=np.array(windows_per_subject, dtype=np.int64),
                n_kept_windows=np.array(windows_per_subject, dtype=np.int64),
            )


def test_dementia_resample_filter_artifact_gate_and_regional_features() -> None:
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

    assert not is_clean_dementia_window(filtered_cn * 20.0)
    assert not is_clean_dementia_window(np.zeros_like(filtered_cn))

    feats_cn = extract_dementia_features(
        filtered_cn, fs=DEMENTIA_TARGET_FS, ch_names=DEMENTIA_CHANNELS_10_20
    )
    per_ch_len = len(DEMENTIA_CHANNELS_10_20) * (len(DEMENTIA_BANDS) + 9)
    regional_len = len(DEMENTIA_REGIONS) * 5 + 3 + len(DEMENTIA_ASYMMETRY_PAIRS) * 2
    expected_len = per_ch_len + regional_len
    feat_names = get_dementia_feature_names(
        len(DEMENTIA_CHANNELS_10_20), ch_names=DEMENTIA_CHANNELS_10_20
    )
    assert feats_cn.shape == (expected_len,)
    assert len(feat_names) == expected_len
    assert "frontal_minus_posterior_theta_alpha" in feat_names
    assert "asym_FP1_FP2_rel_alpha" in feat_names
    assert np.all(np.isfinite(feats_cn))

    # AD-like theta/delta > CN-like alpha-dominant slowing ratios
    raw_ad_500 = generate_synthetic_dementia_window(
        group="A",
        n_channels=len(DEMENTIA_CHANNELS_10_20),
        fs=DEMENTIA_NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=11,
    )
    filtered_ad = preprocess_dementia_window(raw_ad_500, fs=DEMENTIA_NATIVE_FS)
    feats_ad = extract_dementia_features(filtered_ad, fs=DEMENTIA_TARGET_FS)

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


def test_dementia_logreg_compare_multiclass_and_live_prediction(tmp_path: Path) -> None:
    processed_dir = tmp_path / "dementia_processed"
    _create_synthetic_dementia_npz_dir(
        processed_dir=processed_dir,
        groups_counts={"C": 6, "A": 6, "F": 6},
        windows_per_subject=6,
    )

    # Binary comparison (RF vs Window L2 LogReg vs Subject-Mean L2 LogReg)
    bin_cmp = compare_dementia_models(
        processed_dir=processed_dir,
        mode="binary",
        n_splits=3,
        n_estimators=25,
    )
    assert len(bin_cmp["results"]) == 3
    for res in bin_cmp["results"]:
        assert res["subject_roc_auc"] >= 0.9
        assert res["confusion_matrix"].shape == (2, 2)

    # 3-class (CN=0, AD=1, FTD=2) L2 LogReg CV & comparison
    multi_cv = run_dementia_cv(
        processed_dir=processed_dir,
        mode="multiclass",
        model_type="logreg",
        n_splits=3,
    )
    assert multi_cv["class_names"] == ["CN", "AD", "FTD"]
    assert multi_cv["n_subjects"] == 18
    assert multi_cv["confusion_matrix"].shape == (3, 3)
    assert 0.0 <= multi_cv["subject_roc_auc"] <= 1.0
    assert set(multi_cv["per_class_recall"]) == {"CN", "AD", "FTD"}

    multi_cmp = compare_dementia_models(
        processed_dir=processed_dir,
        mode="multiclass",
        n_splits=3,
        n_estimators=25,
    )
    assert len(multi_cmp["results"]) == 3

    # Train & evaluate binary LogReg
    bin_model_path = tmp_path / "dementia_binary_logreg.joblib"
    bin_bundle = train_dementia_model(
        processed_dir=processed_dir,
        model_path=bin_model_path,
        mode="binary",
        model_type="logreg",
    )
    assert bin_model_path.exists()
    assert set(bin_bundle["train_subject_ids"]).isdisjoint(
        set(bin_bundle["test_subject_ids"])
    )
    bin_eval = evaluate_dementia_model(
        processed_dir=processed_dir,
        model_path=bin_model_path,
        mode="binary",
        model_type="logreg",
    )
    assert bin_eval["n_subjects"] == len(bin_bundle["test_subject_ids"])

    # Train & evaluate 3-class LogReg
    multi_model_path = tmp_path / "dementia_multiclass_logreg.joblib"
    multi_bundle = train_dementia_model(
        processed_dir=processed_dir,
        model_path=multi_model_path,
        mode="multiclass",
        model_type="logreg",
    )
    assert multi_model_path.exists()
    assert set(multi_bundle["train_subject_ids"]).isdisjoint(
        set(multi_bundle["test_subject_ids"])
    )
    multi_eval = evaluate_dementia_model(
        processed_dir=processed_dir,
        model_path=multi_model_path,
        mode="multiclass",
        model_type="logreg",
    )
    assert multi_eval["confusion_matrix"].shape == (3, 3)

    # End-to-end 3-class live window prediction sums to 1.0
    for grp in ("C", "A", "F"):
        raw_win = generate_synthetic_dementia_window(grp, fs=DEMENTIA_TARGET_FS, seed=80)
        pred = predict_dementia_window(
            raw_win, fs=DEMENTIA_TARGET_FS, model_bundle=multi_bundle
        )
        assert pred["label"] in {"Healthy", "AD Risk", "FTD Risk", "Inconclusive"}
        prob_sum = sum(pred["probabilities"].values())
        assert np.isclose(prob_sum, 1.0, atol=1e-6)
