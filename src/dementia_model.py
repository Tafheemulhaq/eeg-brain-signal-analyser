"""Strict subject-level training, StratifiedGroupKFold CV, and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
)

from src.config import (
    DEMENTIA_CV_FOLDS,
    DEMENTIA_INCONCLUSIVE_HIGH,
    DEMENTIA_INCONCLUSIVE_LOW,
    DEMENTIA_MODEL_PATH,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_PROCESSED_DIR,
    DEMENTIA_TARGET_FS,
    DEMENTIA_TEST_SIZE,
    DEMENTIA_WINDOW_SEC,
    RANDOM_STATE,
)
from src.dementia_features import get_dementia_feature_names
from src.dementia_loader import load_dementia_dataset


def build_dementia_classifier(
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
) -> RandomForestClassifier:
    """Create a lightweight, regularized CPU Random Forest for resting-state EEG."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )


def aggregate_subject_predictions(
    y_win: np.ndarray,
    probs_win: np.ndarray,
    groups_win: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Average window probability predictions per held-out subject."""
    unique_subjects = sorted({str(g) for g in groups_win})
    subj_true: list[int] = []
    subj_probs: list[np.ndarray] = []

    for sid in unique_subjects:
        mask = groups_win == sid
        subj_true.append(int(y_win[mask][0]))
        subj_probs.append(np.mean(probs_win[mask], axis=0))

    probs_arr = np.vstack(subj_probs)
    preds_arr = np.argmax(probs_arr, axis=1)
    return unique_subjects, np.array(subj_true, dtype=np.int64), probs_arr, preds_arr


def compute_dementia_metrics(
    y_win: np.ndarray,
    probs_win: np.ndarray,
    groups_win: np.ndarray,
    mode: str,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute both window-level and subject-level metrics."""
    win_preds = np.argmax(probs_win, axis=1)
    unique_subjects, subj_true, subj_probs, subj_preds = aggregate_subject_predictions(
        y_win=y_win,
        probs_win=probs_win,
        groups_win=groups_win,
    )

    n_classes = len(class_names)
    labels = list(range(n_classes))

    if mode == "binary":
        win_auc = (
            float(roc_auc_score(y_win, probs_win[:, 1]))
            if len(np.unique(y_win)) >= 2
            else float("nan")
        )
        win_bal_acc = float(balanced_accuracy_score(y_win, win_preds))
        win_f1 = float(f1_score(y_win, win_preds, pos_label=1, zero_division=0))

        subj_auc = (
            float(roc_auc_score(subj_true, subj_probs[:, 1]))
            if len(np.unique(subj_true)) >= 2
            else float("nan")
        )
        subj_bal_acc = float(balanced_accuracy_score(subj_true, subj_preds))
        subj_sens = float(recall_score(subj_true, subj_preds, pos_label=1, zero_division=0))
        subj_spec = float(recall_score(subj_true, subj_preds, pos_label=0, zero_division=0))
        subj_f1 = float(f1_score(subj_true, subj_preds, pos_label=1, zero_division=0))
        cm = confusion_matrix(subj_true, subj_preds, labels=labels)

        return {
            "mode": mode,
            "class_names": class_names,
            "n_windows": len(y_win),
            "n_subjects": len(unique_subjects),
            "window_roc_auc": win_auc,
            "window_balanced_accuracy": win_bal_acc,
            "window_f1": win_f1,
            "subject_roc_auc": subj_auc,
            "subject_balanced_accuracy": subj_bal_acc,
            "subject_sensitivity": subj_sens,
            "subject_specificity": subj_spec,
            "subject_f1": subj_f1,
            "confusion_matrix": cm,
            "subject_ids": unique_subjects,
            "subject_true": subj_true,
            "subject_probs": subj_probs,
            "subject_preds": subj_preds,
        }

    # Multiclass (CN=0, FTD=1, AD=2)
    win_macro_f1 = float(f1_score(y_win, win_preds, average="macro", zero_division=0))
    win_bal_acc = float(balanced_accuracy_score(y_win, win_preds))
    subj_macro_f1 = float(
        f1_score(subj_true, subj_preds, average="macro", zero_division=0)
    )
    subj_bal_acc = float(balanced_accuracy_score(subj_true, subj_preds))
    cm = confusion_matrix(subj_true, subj_preds, labels=labels)

    return {
        "mode": mode,
        "class_names": class_names,
        "n_windows": len(y_win),
        "n_subjects": len(unique_subjects),
        "window_macro_f1": win_macro_f1,
        "window_balanced_accuracy": win_bal_acc,
        "subject_macro_f1": subj_macro_f1,
        "subject_balanced_accuracy": subj_bal_acc,
        "confusion_matrix": cm,
        "subject_ids": unique_subjects,
        "subject_true": subj_true,
        "subject_probs": subj_probs,
        "subject_preds": subj_preds,
    }


def run_dementia_cv(
    processed_dir: Path = DEMENTIA_PROCESSED_DIR,
    mode: str = "binary",
    n_splits: int = DEMENTIA_CV_FOLDS,
    loso: bool = False,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run strict subject-grouped StratifiedGroupKFold or LOSO cross-validation."""
    dataset = load_dementia_dataset(processed_dir=processed_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]
    subj_labels: np.ndarray = dataset["subject_labels"]  # type: ignore[assignment]
    class_names: list[str] = dataset["class_names"]  # type: ignore[assignment]

    _, class_subject_counts = np.unique(subj_labels, return_counts=True)
    min_class_subjects = int(np.min(class_subject_counts))
    n_classes = len(class_names)

    if loso:
        splitter = LeaveOneGroupOut()
        split_iter = splitter.split(x_feat, y_all, groups)
        cv_name = f"LOSO ({len(subj_labels)} subjects)"
    else:
        actual_splits = max(2, min(int(n_splits), min_class_subjects))
        splitter = StratifiedGroupKFold(n_splits=actual_splits)
        split_iter = splitter.split(x_feat, y_all, groups)
        cv_name = f"{actual_splits}-fold StratifiedGroupKFold"

    oof_probs = np.zeros((len(y_all), n_classes), dtype=np.float64)
    oof_mask = np.zeros(len(y_all), dtype=bool)

    for train_idx, test_idx in split_iter:
        train_subjects = set(groups[train_idx])
        test_subjects = set(groups[test_idx])
        if not train_subjects.isdisjoint(test_subjects):
            raise AssertionError("Subject leakage detected across CV fold!")

        clf = build_dementia_classifier(
            n_estimators=n_estimators, random_state=random_state
        )
        clf.fit(x_feat[train_idx], y_all[train_idx])
        fold_probs = clf.predict_proba(x_feat[test_idx])

        # Align columns in case a tiny synthetic fold lacks a class
        aligned = np.zeros((len(test_idx), n_classes), dtype=np.float64)
        for col_idx, cls_id in enumerate(clf.classes_):
            aligned[:, int(cls_id)] = fold_probs[:, col_idx]
        oof_probs[test_idx] = aligned
        oof_mask[test_idx] = True

    if not np.all(oof_mask):
        raise RuntimeError("Not all windows received out-of-fold predictions.")

    metrics = compute_dementia_metrics(
        y_win=y_all,
        probs_win=oof_probs,
        groups_win=groups,
        mode=mode,
        class_names=class_names,
    )
    metrics["cv_name"] = cv_name
    return metrics


def train_dementia_model(
    processed_dir: Path = DEMENTIA_PROCESSED_DIR,
    model_path: Path = DEMENTIA_MODEL_PATH,
    mode: str = "binary",
    test_size: float = DEMENTIA_TEST_SIZE,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train on deterministic 80/20 subject-stratified split and save joblib bundle."""
    dataset = load_dementia_dataset(processed_dir=processed_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]
    subject_ids: list[str] = dataset["subject_ids"]  # type: ignore[assignment]
    subject_labels: np.ndarray = dataset["subject_labels"]  # type: ignore[assignment]
    ch_names: list[str] = dataset["ch_names"]  # type: ignore[assignment]
    class_names: list[str] = dataset["class_names"]  # type: ignore[assignment]

    n_subjects = len(subject_ids)
    n_classes = len(class_names)
    if n_subjects < n_classes * 2:
        raise ValueError(
            f"Need at least {n_classes * 2} subjects for stratified 80/20 split, got {n_subjects}."
        )

    test_count = max(n_classes, round(n_subjects * test_size))
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=test_count, random_state=random_state
    )
    train_sub_idx, test_sub_idx = next(sss.split(subject_ids, subject_labels))
    train_subject_ids = [subject_ids[i] for i in train_sub_idx]
    test_subject_ids = [subject_ids[i] for i in test_sub_idx]

    train_set = set(train_subject_ids)
    test_set = set(test_subject_ids)
    if not train_set.isdisjoint(test_set):
        raise AssertionError("Subject overlap between train and test splits!")

    train_mask = np.isin(groups, train_subject_ids)
    clf = build_dementia_classifier(
        n_estimators=n_estimators, random_state=random_state
    )
    clf.fit(x_feat[train_mask], y_all[train_mask])

    n_channels = len(ch_names)
    bundle: dict[str, Any] = {
        "model": clf,
        "model_name": "dementia_rf",
        "mode": mode,
        "class_names": class_names,
        "target_fs": DEMENTIA_TARGET_FS,
        "window_sec": DEMENTIA_WINDOW_SEC,
        "notch_freq": DEMENTIA_NOTCH_FREQ,
        "n_channels": n_channels,
        "ch_names": ch_names,
        "feature_names": get_dementia_feature_names(n_channels),
        "train_subject_ids": train_subject_ids,
        "test_subject_ids": test_subject_ids,
        "inconclusive_low": DEMENTIA_INCONCLUSIVE_LOW,
        "inconclusive_high": DEMENTIA_INCONCLUSIVE_HIGH,
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def evaluate_dementia_model(
    processed_dir: Path = DEMENTIA_PROCESSED_DIR,
    model_path: Path = DEMENTIA_MODEL_PATH,
) -> dict[str, Any]:
    """Evaluate saved dementia model strictly on its held-out test subjects."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained dementia model not found at {model_path}. "
            "Run --task dementia --train first."
        )

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    mode = str(bundle["mode"])
    class_names: list[str] = list(bundle["class_names"])
    test_subject_ids: list[str] = list(bundle["test_subject_ids"])
    train_subject_ids: set[str] = set(bundle.get("train_subject_ids", []))

    if not train_subject_ids.isdisjoint(set(test_subject_ids)):
        raise AssertionError("Subject overlap detected in saved model metadata!")

    dataset = load_dementia_dataset(processed_dir=processed_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]

    test_mask = np.isin(groups, test_subject_ids)
    if not np.any(test_mask):
        raise RuntimeError(
            f"None of the held-out test subjects {test_subject_ids} found in {processed_dir}."
        )

    raw_probs = clf.predict_proba(x_feat[test_mask])
    n_classes = len(class_names)
    aligned = np.zeros((int(np.sum(test_mask)), n_classes), dtype=np.float64)
    for col_idx, cls_id in enumerate(clf.classes_):
        aligned[:, int(cls_id)] = raw_probs[:, col_idx]

    return compute_dementia_metrics(
        y_win=y_all[test_mask],
        probs_win=aligned,
        groups_win=groups[test_mask],
        mode=mode,
        class_names=class_names,
    )
