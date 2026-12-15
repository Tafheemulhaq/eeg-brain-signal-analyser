"""Fast synthetic unit tests for the shared 8-channel 10-20 headset benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.generate_sample_data import (
    generate_sample_dataset,
    generate_synthetic_dementia_window,
)
from src.config import (
    COMMON_BIPOLAR_CHANNELS,
    DEMENTIA_BANDS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_MULTICLASS_GROUPS,
    DEMENTIA_NATIVE_FS,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_TARGET_FS,
    DEMENTIA_WINDOW_SEC,
    HEADSET_8CH_ELECTRODES,
    NATIVE_FS,
    SEIZURE_8CH_BIPOLAR_CHANNELS,
)
from src.dementia_features import (
    extract_dementia_features,
    get_dementia_feature_names,
    preprocess_dementia_window,
)
from src.dementia_inference import predict_dementia_window
from src.dementia_model import run_dementia_cv, train_dementia_model
from src.inference import predict_window
from src.model import run_loso_cv, train_model
from src.montage import (
    derive_chbmit_8ch_bipolar,
    referential_8ch_to_seizure_bipolar,
    select_dementia_8ch_referential,
)

_REF_ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def test_exact_kirchhoff_equivalence_18ch_vs_8ch() -> None:
    rng = np.random.default_rng(123)
    n_samples = 512
    # 19-channel referential EEG waveforms ordered as DEMENTIA_CHANNELS_10_20
    ref_19ch = rng.normal(0.0, 25.0, size=(len(DEMENTIA_CHANNELS_10_20), n_samples))
    ref_map = {ch: ref_19ch[idx] for idx, ch in enumerate(DEMENTIA_CHANNELS_10_20)}

    # Construct standard 18-ch CHB-MIT bipolar pairs from the 19-ch referential array
    chb_18ch = np.empty((len(COMMON_BIPOLAR_CHANNELS), n_samples), dtype=np.float64)
    for idx, pair_name in enumerate(COMMON_BIPOLAR_CHANNELS):
        a, b = pair_name.split("-")
        ch_a = _REF_ALIAS.get(a, a)
        ch_b = _REF_ALIAS.get(b, b)
        chb_18ch[idx] = ref_map[ch_a] - ref_map[ch_b]

    # Slice 8 headset channels (also test lowercase / T7,T8 aliasing)
    aliased_names = [
        {"T3": "t7", "T4": "EEG T8-REF"}.get(ch, ch.lower())
        for ch in DEMENTIA_CHANNELS_10_20
    ]
    ref_8ch = select_dementia_8ch_referential(ref_19ch, aliased_names)
    assert ref_8ch.shape == (len(HEADSET_8CH_ELECTRODES), n_samples)

    from_chbmit = derive_chbmit_8ch_bipolar(chb_18ch, COMMON_BIPOLAR_CHANNELS)
    from_headset = referential_8ch_to_seizure_bipolar(ref_8ch)

    assert from_chbmit.shape == (len(SEIZURE_8CH_BIPOLAR_CHANNELS), n_samples)
    assert from_headset.shape == (len(SEIZURE_8CH_BIPOLAR_CHANNELS), n_samples)
    assert np.allclose(from_chbmit, from_headset, atol=1e-10)


def test_dementia_8ch_features_no_nans_and_slowing_sensitivity() -> None:
    raw_cn = generate_synthetic_dementia_window(
        group="C",
        n_channels=len(HEADSET_8CH_ELECTRODES),
        fs=DEMENTIA_NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=31,
    )
    raw_ad = generate_synthetic_dementia_window(
        group="A",
        n_channels=len(HEADSET_8CH_ELECTRODES),
        fs=DEMENTIA_NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=32,
    )

    filt_cn = preprocess_dementia_window(raw_cn, fs=DEMENTIA_NATIVE_FS)
    filt_ad = preprocess_dementia_window(raw_ad, fs=DEMENTIA_NATIVE_FS)

    feats_cn = extract_dementia_features(
        filt_cn, fs=DEMENTIA_TARGET_FS, ch_names=HEADSET_8CH_ELECTRODES
    )
    feats_ad = extract_dementia_features(
        filt_ad, fs=DEMENTIA_TARGET_FS, ch_names=HEADSET_8CH_ELECTRODES
    )

    # 8 ch * 14 + 4 regions * 5 + 3 gradients + 4 pairs * 2 = 143 features
    expected_len = len(HEADSET_8CH_ELECTRODES) * (len(DEMENTIA_BANDS) + 9) + 20 + 3 + 8
    feat_names = get_dementia_feature_names(
        len(HEADSET_8CH_ELECTRODES), ch_names=HEADSET_8CH_ELECTRODES
    )
    assert feats_cn.shape == (expected_len,)
    assert len(feat_names) == expected_len
    assert np.all(np.isfinite(feats_cn))
    assert np.all(np.isfinite(feats_ad))
    assert "frontal_minus_posterior_theta_alpha" in feat_names
    assert "asym_F3_F4_rel_alpha" in feat_names

    # Slowing ratios (Theta/Alpha, Delta/Alpha, Slow/Fast) must be higher in AD-like EEG
    assert feats_ad[5] > feats_cn[5]
    assert feats_ad[6] > feats_cn[6]
    assert feats_ad[7] > feats_cn[7]


def test_end_to_end_8ch_headset_feeds_both_models(tmp_path: Path) -> None:
    # 1. Train 8-ch seizure model on synthetic 8-ch feature files
    sz_dir = tmp_path / "seizure_8ch"
    sz_model_path = tmp_path / "seizure_rf_8ch.joblib"
    generate_sample_dataset(
        subjects=["chb01", "chb02", "chb08"],
        processed_dir=sz_dir,
        windows_per_class=10,
        seed=42,
        montage="8ch",
    )
    sz_bundle = train_model(
        train_subjects=["chb01", "chb02"],
        processed_dir=sz_dir,
        model_path=sz_model_path,
        n_estimators=20,
        montage="8ch",
    )
    assert sz_bundle["n_channels"] == 8
    sz_loso = run_loso_cv(
        subjects=["chb01", "chb02", "chb08"],
        processed_dir=sz_dir,
        n_estimators=15,
        montage="8ch",
    )
    assert len(sz_loso["folds"]) == 3

    # 2. Train 8-ch dementia model on synthetic 8-ch feature files
    dem_dir = tmp_path / "dementia_8ch"
    dem_dir.mkdir(parents=True, exist_ok=True)
    dem_model_path = tmp_path / "dementia_binary_rf_8ch.joblib"
    feat_names = get_dementia_feature_names(
        len(HEADSET_8CH_ELECTRODES), ch_names=HEADSET_8CH_ELECTRODES
    )

    subj_idx = 1
    for grp in ("C", "A"):
        for _ in range(4):
            sid = f"sub-{subj_idx:03d}"
            subj_idx += 1
            rows = []
            for w in range(6):
                raw_500 = generate_synthetic_dementia_window(
                    group=grp,
                    n_channels=len(HEADSET_8CH_ELECTRODES),
                    fs=DEMENTIA_NATIVE_FS,
                    seed=subj_idx * 100 + w,
                )
                filt = preprocess_dementia_window(
                    raw_500, fs=DEMENTIA_NATIVE_FS, notch_freq=DEMENTIA_NOTCH_FREQ
                )
                rows.append(
                    extract_dementia_features(
                        filt, fs=DEMENTIA_TARGET_FS, ch_names=HEADSET_8CH_ELECTRODES
                    ).astype(np.float32)
                )
            np.savez_compressed(
                dem_dir / f"{sid}.npz",
                X_feat=np.stack(rows, axis=0),
                label=np.array(DEMENTIA_MULTICLASS_GROUPS[grp], dtype=np.int64),
                group=np.array(grp),
                mmse=np.array(18.0 if grp == "A" else 29.0, dtype=np.float64),
                subject_id=np.array(sid),
                montage=np.array("8ch"),
                ch_names=np.array(HEADSET_8CH_ELECTRODES),
                feature_names=np.array(feat_names),
            )

    dem_cv = run_dementia_cv(
        processed_dir=dem_dir,
        mode="binary",
        model_type="rf",
        n_splits=2,
        n_estimators=20,
        montage="8ch",
    )
    assert dem_cv["n_subjects"] == 8
    dem_bundle = train_dementia_model(
        processed_dir=dem_dir,
        model_path=dem_model_path,
        mode="binary",
        model_type="rf",
        n_estimators=20,
        montage="8ch",
    )
    assert dem_bundle["n_channels"] == 8

    # 3. Single synthetic (8, 1024) @ 256 Hz headset clip feeds BOTH models cleanly
    headset_clip = generate_synthetic_dementia_window(
        group="A",
        n_channels=len(HEADSET_8CH_ELECTRODES),
        fs=NATIVE_FS,
        duration_sec=DEMENTIA_WINDOW_SEC,
        seed=999,
    )
    assert headset_clip.shape == (8, int(NATIVE_FS * DEMENTIA_WINDOW_SEC))

    # Seizure inference on 2s slice converted to 8-ch bipolar
    bipolar_2s = referential_8ch_to_seizure_bipolar(headset_clip[:, :512])
    sz_res = predict_window(bipolar_2s, fs=NATIVE_FS, model_bundle=sz_bundle)
    assert sz_res["label"] in {"Seizure", "Non-Seizure", "Inconclusive"}
    assert 0.0 <= sz_res["probability"] <= 1.0

    # Dementia inference directly on 4s referential 8-ch clip
    dem_res = predict_dementia_window(
        headset_clip, fs=NATIVE_FS, model_bundle=dem_bundle
    )
    assert dem_res["label"] in {"Healthy", "Inconclusive", "AD Risk"}
    assert 0.0 <= dem_res["ad_probability"] <= 1.0
