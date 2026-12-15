"""Training, continuous LOSO cross-validation, and threshold sweep evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import (
    ALARM_REFRACTORY_SEC,
    ALL_SUBJECTS,
    INCONCLUSIVE_LOW,
    MIN_CONSECUTIVE_WINDOWS,
    NOTCH_FREQ,
    PROCESSED_DIR,
    RANDOM_STATE,
    RECOMMENDED_THRESHOLD,
    RECOMMENDED_THRESHOLD_CAP,
    SEIZURE_DETECTION_TAIL_SEC,
    SMOOTH_WINDOW,
    TARGET_FS,
    TEST_SUBJECTS,
    THRESHOLD_SWEEP,
    TRAIN_NON_SEIZURE_RATIO,
    TRAIN_SUBJECTS,
    WINDOW_SEC,
)
from src.data_loader import (
    get_seizure_model_path,
    get_seizure_processed_dir,
    load_processed_split_details,
    sample_training_fold,
)
from src.features import get_feature_names
from src.inference import apply_consecutive_threshold, smooth_probabilities


def fit_calibrated_rf(
    x_features: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
) -> CalibratedClassifierCV:
    """Fit a calibrated Random Forest on a pre-extracted feature matrix."""
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("Training set must contain both seizure and non-seizure samples.")

    min_class_count = int(np.min(class_counts))
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    base_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_rf,
        method="sigmoid",
        cv=cv,
    )
    calibrated.fit(x_features, y_train)
    return calibrated


def train_model(
    train_subjects: list[str] = TRAIN_SUBJECTS,
    processed_dir: Path | None = None,
    model_path: Path | None = None,
    n_estimators: int = 200,
    non_seizure_ratio: int = TRAIN_NON_SEIZURE_RATIO,
    random_state: int = RANDOM_STATE,
    montage: str = "full",
) -> dict[str, Any]:
    """Train a calibrated Random Forest on 1:N sampled training subjects and save it."""
    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_seizure_processed_dir(montage)
    )
    resolved_model_path = (
        Path(model_path)
        if model_path is not None
        else get_seizure_model_path(montage)
    )
    x_features, y_train, n_channels = sample_training_fold(
        train_subjects=train_subjects,
        processed_dir=resolved_dir,
        non_seizure_ratio=non_seizure_ratio,
        seed=random_state,
    )
    calibrated = fit_calibrated_rf(
        x_features=x_features,
        y_train=y_train,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    bundle: dict[str, Any] = {
        "model": calibrated,
        "model_name": "seizure_rf" if montage == "full" else "seizure_rf_8ch",
        "montage": montage,
        "target_fs": TARGET_FS,
        "n_channels": n_channels,
        "feature_names": get_feature_names(n_channels),
        "notch_freq": NOTCH_FREQ,
        "inconclusive_low": INCONCLUSIVE_LOW,
        "inconclusive_high": RECOMMENDED_THRESHOLD,
        "recommended_threshold": RECOMMENDED_THRESHOLD,
        "smooth_window": SMOOTH_WINDOW,
        "min_consecutive": MIN_CONSECUTIVE_WINDOWS,
        "refractory_sec": ALARM_REFRACTORY_SEC,
        "train_subjects": list(train_subjects),
    }

    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, resolved_model_path)
    return bundle


def _group_alarm_events(
    preds: np.ndarray,
    recording_ids: np.ndarray,
    timestamps: np.ndarray,
) -> list[tuple[str, float, float]]:
    """Group consecutive positive predictions within a recording into alarm events."""
    alarms: list[tuple[str, float, float]] = []
    n = len(preds)
    idx = 0
    while idx < n:
        if preds[idx] == 1:
            rec = str(recording_ids[idx])
            start_t = float(timestamps[idx])
            end_t = start_t + WINDOW_SEC
            idx += 1
            while idx < n and preds[idx] == 1 and str(recording_ids[idx]) == rec:
                end_t = float(timestamps[idx]) + WINDOW_SEC
                idx += 1
            alarms.append((rec, start_t, end_t))
        else:
            idx += 1
    return alarms


def compute_event_metrics(
    preds: np.ndarray,
    recording_ids: np.ndarray,
    timestamps: np.ndarray,
    events: list[tuple[str, float, float]],
    non_seizure_hours: float,
    tail_sec: float = SEIZURE_DETECTION_TAIL_SEC,
    refractory_sec: float = ALARM_REFRACTORY_SEC,
) -> dict[str, Any]:
    """Compute seizure event sensitivity and cooldown-grouped false alarms per hour."""
    alarms = _group_alarm_events(preds, recording_ids, timestamps)

    detected = 0
    for ev_rec, ev_start, ev_end in events:
        if any(
            al_rec == ev_rec and al_end > ev_start and al_start < (ev_end + tail_sec)
            for al_rec, al_start, al_end in alarms
        ):
            detected += 1

    false_alarm_events = 0
    last_fa_end_by_rec: dict[str, float] = {}
    for al_rec, al_start, al_end in alarms:
        overlaps_seizure = any(
            ev_rec == al_rec and al_end > ev_start and al_start < (ev_end + tail_sec)
            for ev_rec, ev_start, ev_end in events
        )
        if overlaps_seizure:
            continue

        last_end = last_fa_end_by_rec.get(al_rec)
        if last_end is None or (al_start - last_end) >= refractory_sec:
            false_alarm_events += 1
            last_fa_end_by_rec[al_rec] = al_end
        else:
            last_fa_end_by_rec[al_rec] = max(last_end, al_end)

    total_seizures = len(events)
    event_sensitivity = (
        float(detected / total_seizures) if total_seizures > 0 else float("nan")
    )
    fa_per_hour = (
        float(false_alarm_events / non_seizure_hours) if non_seizure_hours > 0 else 0.0
    )

    return {
        "detected_seizures": detected,
        "total_seizures": total_seizures,
        "event_sensitivity": event_sensitivity,
        "false_alarm_events": false_alarm_events,
        "smoothed_false_alarms_per_hour": fa_per_hour,
    }


def _evaluate_at_threshold(
    y_test: np.ndarray,
    smoothed_probs: np.ndarray,
    recording_ids: np.ndarray,
    timestamps: np.ndarray,
    events: list[tuple[str, float, float]],
    non_seizure_hours: float,
    threshold: float,
    min_consecutive: int,
    refractory_sec: float,
) -> dict[str, Any]:
    """Evaluate window-level and event-level metrics at a specific threshold."""
    preds = apply_consecutive_threshold(
        smoothed_probs,
        threshold=threshold,
        recording_ids=recording_ids,
        min_consecutive=min_consecutive,
    )
    win_sensitivity = float(recall_score(y_test, preds, pos_label=1, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    event_metrics = compute_event_metrics(
        preds=preds,
        recording_ids=recording_ids,
        timestamps=timestamps,
        events=events,
        non_seizure_hours=non_seizure_hours,
        refractory_sec=refractory_sec,
    )
    return {
        "threshold": float(threshold),
        "window_sensitivity": win_sensitivity,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        **event_metrics,
    }


def select_best_threshold(
    sweep_results: list[dict[str, Any]],
    safety_margin: float = 0.05,
    margin_cap: float = RECOMMENDED_THRESHOLD_CAP,
) -> float:
    """Pick the highest-window-sensitivity threshold tied for best Event Sens & FA/Hr."""
    if not sweep_results:
        return RECOMMENDED_THRESHOLD

    best_row = max(
        sweep_results,
        key=lambda row: (
            0.0 if np.isnan(row["event_sensitivity"]) else row["event_sensitivity"],
            -row["smoothed_false_alarms_per_hour"],
            row["window_sensitivity"],
            -row["threshold"],
        ),
    )
    chosen = float(best_row["threshold"])
    if chosen < margin_cap:
        return min(float(margin_cap), round(chosen + safety_margin, 2))
    return chosen


def evaluate_continuous_subject(
    clf: Any,
    test_subjects: list[str],
    processed_dir: Path = PROCESSED_DIR,
    threshold: float = RECOMMENDED_THRESHOLD,
    sweep_thresholds: tuple[float, ...] = THRESHOLD_SWEEP,
    smooth_window: int = SMOOTH_WINDOW,
    min_consecutive: int = MIN_CONSECUTIVE_WINDOWS,
    refractory_sec: float = ALARM_REFRACTORY_SEC,
) -> dict[str, Any]:
    """Evaluate a fitted classifier on continuous held-out subject feature matrices."""
    details = load_processed_split_details(test_subjects, processed_dir=processed_dir)
    x_features: np.ndarray = details["X_feat"]  # type: ignore[assignment]
    y_test: np.ndarray = details["y"]  # type: ignore[assignment]
    recording_ids: np.ndarray = details["recording_ids"]  # type: ignore[assignment]
    timestamps: np.ndarray = details["timestamps"]  # type: ignore[assignment]
    events: list[tuple[str, float, float]] = details["events"]  # type: ignore[assignment]
    stored_hours = float(details["non_seizure_hours"])  # type: ignore[arg-type]

    raw_probs = clf.predict_proba(x_features)[:, 1]
    smoothed_probs = smooth_probabilities(
        raw_probs,
        recording_ids=recording_ids,
        window_size=smooth_window,
    )

    if len(np.unique(y_test)) >= 2:
        raw_roc_auc = float(roc_auc_score(y_test, raw_probs))
        smoothed_roc_auc = float(roc_auc_score(y_test, smoothed_probs))
    else:
        raw_roc_auc = float("nan")
        smoothed_roc_auc = float("nan")

    eval_non_seizure_hours = max(
        stored_hours, (int(np.sum(y_test == 0)) * WINDOW_SEC) / 3600.0
    )

    sweep_results = [
        _evaluate_at_threshold(
            y_test=y_test,
            smoothed_probs=smoothed_probs,
            recording_ids=recording_ids,
            timestamps=timestamps,
            events=events,
            non_seizure_hours=eval_non_seizure_hours,
            threshold=thr,
            min_consecutive=min_consecutive,
            refractory_sec=refractory_sec,
        )
        for thr in sweep_thresholds
    ]

    best_threshold = select_best_threshold(sweep_results)
    primary = _evaluate_at_threshold(
        y_test=y_test,
        smoothed_probs=smoothed_probs,
        recording_ids=recording_ids,
        timestamps=timestamps,
        events=events,
        non_seizure_hours=eval_non_seizure_hours,
        threshold=float(threshold),
        min_consecutive=min_consecutive,
        refractory_sec=refractory_sec,
    )

    return {
        "test_subjects": list(test_subjects),
        "n_windows": len(y_test),
        "n_seizure_windows": int(np.sum(y_test == 1)),
        "n_non_seizure_windows": int(np.sum(y_test == 0)),
        "evaluated_non_seizure_hours": float(eval_non_seizure_hours),
        "smooth_window": int(smooth_window),
        "min_consecutive": int(min_consecutive),
        "refractory_sec": float(refractory_sec),
        "recommended_threshold": float(threshold),
        "best_sweep_threshold": best_threshold,
        "roc_auc": raw_roc_auc,
        "smoothed_roc_auc": smoothed_roc_auc,
        "sensitivity": primary["window_sensitivity"],
        "window_sensitivity": primary["window_sensitivity"],
        "event_sensitivity": primary["event_sensitivity"],
        "detected_seizures": primary["detected_seizures"],
        "total_seizures": primary["total_seizures"],
        "false_alarm_events": primary["false_alarm_events"],
        "false_alarms_per_hour": primary["smoothed_false_alarms_per_hour"],
        "smoothed_false_alarms_per_hour": primary["smoothed_false_alarms_per_hour"],
        "tp": primary["tp"],
        "fp": primary["fp"],
        "tn": primary["tn"],
        "fn": primary["fn"],
        "sweep_results": sweep_results,
    }


def evaluate_model(
    test_subjects: list[str] = TEST_SUBJECTS,
    processed_dir: Path | None = None,
    model_path: Path | None = None,
    threshold: float | None = None,
    sweep_thresholds: tuple[float, ...] = THRESHOLD_SWEEP,
    smooth_window: int | None = None,
    min_consecutive: int | None = None,
    refractory_sec: float | None = None,
    montage: str = "full",
) -> dict[str, Any]:
    """Evaluate the saved model on continuous held-out test subject(s)."""
    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_seizure_processed_dir(montage)
    )
    resolved_model_path = (
        Path(model_path)
        if model_path is not None
        else get_seizure_model_path(montage)
    )
    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {resolved_model_path}. Run --train first."
        )

    bundle = joblib.load(resolved_model_path)
    clf = bundle["model"]
    active_threshold = float(
        threshold
        if threshold is not None
        else bundle.get("recommended_threshold", RECOMMENDED_THRESHOLD)
    )
    active_smooth = int(
        smooth_window
        if smooth_window is not None
        else bundle.get("smooth_window", SMOOTH_WINDOW)
    )
    active_consec = int(
        min_consecutive
        if min_consecutive is not None
        else bundle.get("min_consecutive", MIN_CONSECUTIVE_WINDOWS)
    )
    active_refractory = float(
        refractory_sec
        if refractory_sec is not None
        else bundle.get("refractory_sec", ALARM_REFRACTORY_SEC)
    )

    return evaluate_continuous_subject(
        clf=clf,
        test_subjects=test_subjects,
        processed_dir=resolved_dir,
        threshold=active_threshold,
        sweep_thresholds=sweep_thresholds,
        smooth_window=active_smooth,
        min_consecutive=active_consec,
        refractory_sec=active_refractory,
    )


def run_loso_cv(
    subjects: list[str] = ALL_SUBJECTS,
    processed_dir: Path | None = None,
    threshold: float = RECOMMENDED_THRESHOLD,
    smooth_window: int = SMOOTH_WINDOW,
    min_consecutive: int = MIN_CONSECUTIVE_WINDOWS,
    refractory_sec: float = ALARM_REFRACTORY_SEC,
    non_seizure_ratio: int = TRAIN_NON_SEIZURE_RATIO,
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
    montage: str = "full",
) -> dict[str, Any]:
    """Run Leave-One-Subject-Out CV across all subjects at a fixed threshold."""
    if len(subjects) < 2:
        raise ValueError("LOSO CV requires at least 2 subjects.")

    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_seizure_processed_dir(montage)
    )
    folds: list[dict[str, Any]] = []
    for held_out in subjects:
        train_subs = [s for s in subjects if s != held_out]
        x_train, y_train, _ = sample_training_fold(
            train_subjects=train_subs,
            processed_dir=resolved_dir,
            non_seizure_ratio=non_seizure_ratio,
            seed=random_state,
        )
        clf = fit_calibrated_rf(
            x_features=x_train,
            y_train=y_train,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        fold_metrics = evaluate_continuous_subject(
            clf=clf,
            test_subjects=[held_out],
            processed_dir=resolved_dir,
            threshold=threshold,
            sweep_thresholds=(threshold,),
            smooth_window=smooth_window,
            min_consecutive=min_consecutive,
            refractory_sec=refractory_sec,
        )
        folds.append({"subject": held_out, **fold_metrics})

    total_detected = sum(f["detected_seizures"] for f in folds)
    total_seizures = sum(f["total_seizures"] for f in folds)
    total_fa_events = sum(f["false_alarm_events"] for f in folds)
    total_hours = sum(f["evaluated_non_seizure_hours"] for f in folds)

    mean_raw_auc = float(np.nanmean([f["roc_auc"] for f in folds]))
    mean_smooth_auc = float(np.nanmean([f["smoothed_roc_auc"] for f in folds]))
    mean_event_sens = float(np.nanmean([f["event_sensitivity"] for f in folds]))
    pooled_event_sens = (
        float(total_detected / total_seizures) if total_seizures > 0 else float("nan")
    )
    overall_fa_per_hour = (
        float(total_fa_events / total_hours) if total_hours > 0 else 0.0
    )

    return {
        "threshold": float(threshold),
        "smooth_window": int(smooth_window),
        "min_consecutive": int(min_consecutive),
        "refractory_sec": float(refractory_sec),
        "folds": folds,
        "mean_raw_auc": mean_raw_auc,
        "mean_smooth_auc": mean_smooth_auc,
        "mean_event_sensitivity": mean_event_sens,
        "pooled_event_sensitivity": pooled_event_sens,
        "total_detected_seizures": total_detected,
        "total_seizures": total_seizures,
        "total_false_alarm_events": total_fa_events,
        "total_non_seizure_hours": total_hours,
        "overall_false_alarms_per_hour": overall_fa_per_hour,
    }
