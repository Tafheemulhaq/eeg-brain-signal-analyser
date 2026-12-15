"""Subject-level training, L2 LogReg vs RF comparison, and multiclass evaluation."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DEMENTIA_CV_FOLDS,
    DEMENTIA_INCONCLUSIVE_HIGH,
    DEMENTIA_INCONCLUSIVE_LOW,
    DEMENTIA_LOGREG_C_GRID,
    DEMENTIA_MODEL_PATH,
    DEMENTIA_MULTICLASS_MIN_CONFIDENCE,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_TARGET_FS,
    DEMENTIA_TEST_SIZE,
    DEMENTIA_WINDOW_SEC,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.dementia_features import get_dementia_feature_names
from src.dementia_loader import get_dementia_processed_dir, load_dementia_dataset


def get_dementia_model_path(
    mode: str = "binary",
    model_type: str = "logreg",
    montage: str = "full",
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Return canonical artifact path for full or 8ch dementia models."""
    if montage == "8ch":
        return Path(models_dir) / f"dementia_{mode}_{model_type}_8ch.joblib"
    if montage == "full":
        return Path(models_dir) / f"dementia_{mode}_{model_type}.joblib"
    raise ValueError(f"Unsupported montage '{montage}'. Choose 'full' or '8ch'.")


def build_dementia_classifier(
    model_type: str = "logreg",
    c_val: float = 0.05,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Create a lightweight CPU classifier ('rf' or 'logreg') for resting-state EEG."""
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_type in {"logreg", "subj_logreg"}:
        # scikit-learn 1.8+ removed multi_class; 1.10+ deprecated C in favor of alpha=1/C
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kwargs = (
            {"alpha": 1.0 / float(c_val)} if "alpha" in lr_params else {"C": float(c_val)}
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        **reg_kwargs,
                        solver="lbfgs",
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported dementia model_type '{model_type}'.")


def _align_proba_columns(
    raw_probs: np.ndarray,
    classes: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Align predict_proba output columns onto [0 .. n_classes - 1]."""
    aligned = np.zeros((len(raw_probs), n_classes), dtype=np.float64)
    for col_idx, cls_id in enumerate(classes):
        idx = int(cls_id)
        if 0 <= idx < n_classes:
            aligned[:, idx] = raw_probs[:, col_idx]
    return aligned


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


def _aggregate_subject_feature_means(
    x_feat: np.ndarray,
    y_win: np.ndarray,
    groups_win: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Average clean window features into 1 feature vector per subject."""
    unique_subjects = sorted({str(g) for g in groups_win})
    subj_x: list[np.ndarray] = []
    subj_y: list[int] = []
    for sid in unique_subjects:
        mask = groups_win == sid
        subj_x.append(np.mean(x_feat[mask], axis=0))
        subj_y.append(int(y_win[mask][0]))
    return unique_subjects, np.vstack(subj_x), np.array(subj_y, dtype=np.int64)


def _safe_roc_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Compute binary ROC-AUC or 3-class OVR macro ROC-AUC safely."""
    present = np.unique(y_true)
    if len(present) < n_classes:
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))
    row_sums = np.sum(probs, axis=1, keepdims=True)
    norm_probs = np.where(row_sums > 0, probs / np.maximum(row_sums, 1e-12), 1.0 / n_classes)
    return float(roc_auc_score(y_true, norm_probs, multi_class="ovr", average="macro"))


def compute_dementia_subject_metrics(
    subj_ids: list[str],
    subj_true: np.ndarray,
    subj_probs: np.ndarray,
    mode: str,
    class_names: list[str],
    y_win: np.ndarray | None = None,
    probs_win: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute subject-level (and optional window-level) binary or 3-class metrics."""
    n_classes = len(class_names)
    labels = list(range(n_classes))
    subj_preds = np.argmax(subj_probs, axis=1)

    subj_auc = _safe_roc_auc(subj_true, subj_probs, n_classes)
    subj_bal_acc = float(balanced_accuracy_score(subj_true, subj_preds))
    subj_acc = float(accuracy_score(subj_true, subj_preds))
    subj_macro_f1 = float(
        f1_score(subj_true, subj_preds, average="macro", zero_division=0)
    )
    cm = confusion_matrix(subj_true, subj_preds, labels=labels)

    recalls = recall_score(
        subj_true, subj_preds, labels=labels, average=None, zero_division=0
    )
    per_class_recall = {
        class_names[idx]: float(recalls[idx]) for idx in range(n_classes)
    }

    if y_win is not None and probs_win is not None:
        win_preds = np.argmax(probs_win, axis=1)
        win_auc = _safe_roc_auc(y_win, probs_win, n_classes)
        win_bal_acc = float(balanced_accuracy_score(y_win, win_preds))
        win_macro_f1 = float(
            f1_score(y_win, win_preds, average="macro", zero_division=0)
        )
        win_f1 = (
            float(f1_score(y_win, win_preds, pos_label=1, zero_division=0))
            if n_classes == 2
            else win_macro_f1
        )
        n_windows = len(y_win)
    else:
        win_auc = float("nan")
        win_bal_acc = float("nan")
        win_macro_f1 = float("nan")
        win_f1 = float("nan")
        n_windows = 0

    metrics: dict[str, Any] = {
        "mode": mode,
        "class_names": class_names,
        "n_windows": n_windows,
        "n_subjects": len(subj_ids),
        "window_roc_auc": win_auc,
        "window_balanced_accuracy": win_bal_acc,
        "window_macro_f1": win_macro_f1,
        "window_f1": win_f1,
        "subject_roc_auc": subj_auc,
        "subject_balanced_accuracy": subj_bal_acc,
        "subject_accuracy": subj_acc,
        "subject_macro_f1": subj_macro_f1,
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
        "subject_ids": subj_ids,
        "subject_true": subj_true,
        "subject_probs": subj_probs,
        "subject_preds": subj_preds,
    }
    if mode == "binary":
        metrics["subject_sensitivity"] = per_class_recall.get("AD", float("nan"))
        metrics["subject_specificity"] = per_class_recall.get("CN", float("nan"))
        metrics["subject_f1"] = float(
            f1_score(subj_true, subj_preds, pos_label=1, zero_division=0)
        )
    return metrics


def compute_dementia_metrics(
    y_win: np.ndarray,
    probs_win: np.ndarray,
    groups_win: np.ndarray,
    mode: str,
    class_names: list[str],
) -> dict[str, Any]:
    """Aggregate window predictions per subject and compute all metrics."""
    subj_ids, subj_true, subj_probs, _ = aggregate_subject_predictions(
        y_win=y_win,
        probs_win=probs_win,
        groups_win=groups_win,
    )
    return compute_dementia_subject_metrics(
        subj_ids=subj_ids,
        subj_true=subj_true,
        subj_probs=subj_probs,
        mode=mode,
        class_names=class_names,
        y_win=y_win,
        probs_win=probs_win,
    )


def _fit_tuned_window_logreg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    n_classes: int,
    c_grid: tuple[float, ...] = DEMENTIA_LOGREG_C_GRID,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, float]:
    """Tune L2 C strictly inside training subjects via inner StratifiedGroupKFold."""
    _, subj_y = np.unique(groups_train, return_index=True)
    _, counts = np.unique(y_train[subj_y], return_counts=True)
    inner_splits = min(3, int(np.min(counts))) if len(counts) == n_classes else 0

    best_c = 0.05
    if inner_splits >= 2:
        inner_cv = StratifiedGroupKFold(n_splits=inner_splits)
        inner_folds = list(inner_cv.split(x_train, y_train, groups_train))
        best_score = (-1.0, -1.0)

        for c_val in c_grid:
            oof = np.zeros((len(y_train), n_classes), dtype=np.float64)
            for tr_i, val_i in inner_folds:
                pipe = build_dementia_classifier(
                    model_type="logreg", c_val=c_val, random_state=random_state
                )
                pipe.fit(x_train[tr_i], y_train[tr_i])
                oof[val_i] = _align_proba_columns(
                    pipe.predict_proba(x_train[val_i]), pipe.classes_, n_classes
                )

            _, st, sp, _ = aggregate_subject_predictions(y_train, oof, groups_train)
            bal_acc = float(balanced_accuracy_score(st, np.argmax(sp, axis=1)))
            auc = _safe_roc_auc(st, sp, n_classes)
            score = (bal_acc, 0.0 if np.isnan(auc) else auc)
            if score > best_score:
                best_score = score
                best_c = float(c_val)

    final_pipe = build_dementia_classifier(
        model_type="logreg", c_val=best_c, random_state=random_state
    )
    final_pipe.fit(x_train, y_train)
    return final_pipe, best_c


def _fit_tuned_subject_mean_logreg(
    x_train_subj: np.ndarray,
    y_train_subj: np.ndarray,
    n_classes: int,
    c_grid: tuple[float, ...] = DEMENTIA_LOGREG_C_GRID,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, float]:
    """Tune L2 C on subject-mean feature vectors inside training subjects only."""
    _, counts = np.unique(y_train_subj, return_counts=True)
    inner_splits = min(5, int(np.min(counts))) if len(counts) == n_classes else 0

    best_c = 0.05
    if inner_splits >= 2:
        inner_cv = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state
        )
        inner_folds = list(inner_cv.split(x_train_subj, y_train_subj))
        best_score = (-1.0, -1.0)

        for c_val in c_grid:
            oof = np.zeros((len(y_train_subj), n_classes), dtype=np.float64)
            for tr_i, val_i in inner_folds:
                pipe = build_dementia_classifier(
                    model_type="subj_logreg", c_val=c_val, random_state=random_state
                )
                pipe.fit(x_train_subj[tr_i], y_train_subj[tr_i])
                oof[val_i] = _align_proba_columns(
                    pipe.predict_proba(x_train_subj[val_i]), pipe.classes_, n_classes
                )
            bal_acc = float(
                balanced_accuracy_score(y_train_subj, np.argmax(oof, axis=1))
            )
            auc = _safe_roc_auc(y_train_subj, oof, n_classes)
            score = (bal_acc, 0.0 if np.isnan(auc) else auc)
            if score > best_score:
                best_score = score
                best_c = float(c_val)

    final_pipe = build_dementia_classifier(
        model_type="subj_logreg", c_val=best_c, random_state=random_state
    )
    final_pipe.fit(x_train_subj, y_train_subj)
    return final_pipe, best_c


def _evaluate_model_on_splits(
    model_type: str,
    x_feat: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    mode: str,
    class_names: list[str],
    n_estimators: int,
    random_state: int,
) -> dict[str, Any]:
    """Run one model family across precomputed subject-grouped CV splits."""
    n_classes = len(class_names)

    if model_type == "subj_logreg":
        oof_subj_ids: list[str] = []
        oof_subj_true: list[int] = []
        oof_subj_probs: list[np.ndarray] = []
        chosen_cs: list[float] = []

        for train_idx, test_idx in splits:
            _, x_tr_s, y_tr_s = _aggregate_subject_feature_means(
                x_feat[train_idx], y_all[train_idx], groups[train_idx]
            )
            te_ids, x_te_s, y_te_s = _aggregate_subject_feature_means(
                x_feat[test_idx], y_all[test_idx], groups[test_idx]
            )
            pipe, best_c = _fit_tuned_subject_mean_logreg(
                x_tr_s, y_tr_s, n_classes=n_classes, random_state=random_state
            )
            chosen_cs.append(best_c)
            probs_te = _align_proba_columns(
                pipe.predict_proba(x_te_s), pipe.classes_, n_classes
            )
            oof_subj_ids.extend(te_ids)
            oof_subj_true.extend(y_te_s.tolist())
            oof_subj_probs.append(probs_te)

        metrics = compute_dementia_subject_metrics(
            subj_ids=oof_subj_ids,
            subj_true=np.array(oof_subj_true, dtype=np.int64),
            subj_probs=np.vstack(oof_subj_probs),
            mode=mode,
            class_names=class_names,
        )
        metrics["model_type"] = "subj_logreg"
        metrics["label"] = "Subject-Mean L2 LogReg"
        metrics["chosen_cs"] = chosen_cs
        return metrics

    oof_probs = np.zeros((len(y_all), n_classes), dtype=np.float64)
    chosen_cs = []
    for train_idx, test_idx in splits:
        if model_type == "rf":
            clf = build_dementia_classifier(
                model_type="rf", n_estimators=n_estimators, random_state=random_state
            )
            clf.fit(x_feat[train_idx], y_all[train_idx])
        elif model_type == "logreg":
            clf, best_c = _fit_tuned_window_logreg(
                x_feat[train_idx],
                y_all[train_idx],
                groups[train_idx],
                n_classes=n_classes,
                random_state=random_state,
            )
            chosen_cs.append(best_c)
        else:
            raise ValueError(f"Unsupported model_type '{model_type}'.")

        oof_probs[test_idx] = _align_proba_columns(
            clf.predict_proba(x_feat[test_idx]), clf.classes_, n_classes
        )

    metrics = compute_dementia_metrics(
        y_win=y_all,
        probs_win=oof_probs,
        groups_win=groups,
        mode=mode,
        class_names=class_names,
    )
    metrics["model_type"] = model_type
    metrics["label"] = "Random Forest" if model_type == "rf" else "Window L2 LogReg"
    metrics["chosen_cs"] = chosen_cs
    return metrics


def _build_subject_cv_splits(
    x_feat: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    subj_labels: np.ndarray,
    n_splits: int,
    loso: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Generate leakage-free subject-grouped CV splits."""
    _, class_subject_counts = np.unique(subj_labels, return_counts=True)
    min_class_subjects = int(np.min(class_subject_counts))

    if loso:
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(x_feat, y_all, groups))
        cv_name = f"LOSO ({len(subj_labels)} subjects)"
    else:
        actual_splits = max(2, min(int(n_splits), min_class_subjects))
        splitter = StratifiedGroupKFold(n_splits=actual_splits)
        splits = list(splitter.split(x_feat, y_all, groups))
        cv_name = f"{actual_splits}-fold StratifiedGroupKFold"

    for train_idx, test_idx in splits:
        if not set(groups[train_idx]).isdisjoint(set(groups[test_idx])):
            raise AssertionError("Subject leakage detected across CV fold!")

    return splits, cv_name


def run_dementia_cv(
    processed_dir: Path | None = None,
    mode: str = "binary",
    model_type: str = "logreg",
    n_splits: int = DEMENTIA_CV_FOLDS,
    loso: bool = False,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
    montage: str = "full",
) -> dict[str, Any]:
    """Run strict subject-grouped StratifiedGroupKFold or LOSO CV for rf or logreg."""
    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    if model_type == "compare":
        return compare_dementia_models(
            processed_dir=resolved_dir,
            mode=mode,
            n_splits=n_splits,
            loso=loso,
            n_estimators=n_estimators,
            random_state=random_state,
            montage=montage,
        )

    dataset = load_dementia_dataset(processed_dir=resolved_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]
    subj_labels: np.ndarray = dataset["subject_labels"]  # type: ignore[assignment]
    class_names: list[str] = dataset["class_names"]  # type: ignore[assignment]

    splits, cv_name = _build_subject_cv_splits(
        x_feat, y_all, groups, subj_labels, n_splits=n_splits, loso=loso
    )
    metrics = _evaluate_model_on_splits(
        model_type=model_type,
        x_feat=x_feat,
        y_all=y_all,
        groups=groups,
        splits=splits,
        mode=mode,
        class_names=class_names,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    metrics["cv_name"] = cv_name
    metrics["montage"] = montage
    return metrics


def compare_dementia_models(
    processed_dir: Path | None = None,
    mode: str = "binary",
    n_splits: int = DEMENTIA_CV_FOLDS,
    loso: bool = False,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
    montage: str = "full",
) -> dict[str, Any]:
    """Benchmark RF, Window L2 LogReg, and Subject-Mean L2 LogReg on identical folds."""
    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    dataset = load_dementia_dataset(processed_dir=resolved_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]
    subj_labels: np.ndarray = dataset["subject_labels"]  # type: ignore[assignment]
    class_names: list[str] = dataset["class_names"]  # type: ignore[assignment]

    splits, cv_name = _build_subject_cv_splits(
        x_feat, y_all, groups, subj_labels, n_splits=n_splits, loso=loso
    )

    results = [
        _evaluate_model_on_splits(
            model_type=m_type,
            x_feat=x_feat,
            y_all=y_all,
            groups=groups,
            splits=splits,
            mode=mode,
            class_names=class_names,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        for m_type in ("rf", "logreg", "subj_logreg")
    ]
    return {
        "is_comparison": True,
        "cv_name": cv_name,
        "mode": mode,
        "montage": montage,
        "class_names": class_names,
        "n_subjects": len(subj_labels),
        "n_windows": len(y_all),
        "results": results,
    }


def train_dementia_model(
    processed_dir: Path | None = None,
    model_path: Path | None = None,
    mode: str = "binary",
    model_type: str = "logreg",
    test_size: float = DEMENTIA_TEST_SIZE,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
    montage: str = "full",
) -> dict[str, Any]:
    """Train on deterministic 80/20 subject-stratified split and save joblib bundle."""
    if model_type not in {"rf", "logreg"}:
        raise ValueError(
            f"train_dementia_model supports 'rf' or 'logreg', got '{model_type}'."
        )

    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    dataset = load_dementia_dataset(processed_dir=resolved_dir, mode=mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]
    subject_ids: list[str] = dataset["subject_ids"]  # type: ignore[assignment]
    subject_labels: np.ndarray = dataset["subject_labels"]  # type: ignore[assignment]
    ch_names: list[str] = dataset["ch_names"]  # type: ignore[assignment]
    feature_names: list[str] = dataset["feature_names"]  # type: ignore[assignment]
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

    if not set(train_subject_ids).isdisjoint(set(test_subject_ids)):
        raise AssertionError("Subject overlap between train and test splits!")

    train_mask = np.isin(groups, train_subject_ids)
    best_c: float | None = None
    if model_type == "rf":
        clf = build_dementia_classifier(
            model_type="rf", n_estimators=n_estimators, random_state=random_state
        )
        clf.fit(x_feat[train_mask], y_all[train_mask])
    else:
        clf, best_c = _fit_tuned_window_logreg(
            x_feat[train_mask],
            y_all[train_mask],
            groups[train_mask],
            n_classes=n_classes,
            random_state=random_state,
        )

    n_channels = len(ch_names)
    if not feature_names:
        feature_names = get_dementia_feature_names(n_channels, ch_names=ch_names)

    bundle: dict[str, Any] = {
        "model": clf,
        "model_name": f"dementia_{model_type}" if montage == "full" else f"dementia_{model_type}_8ch",
        "model_type": model_type,
        "montage": montage,
        "tuned_C": best_c,
        "mode": mode,
        "class_names": class_names,
        "target_fs": DEMENTIA_TARGET_FS,
        "window_sec": DEMENTIA_WINDOW_SEC,
        "notch_freq": DEMENTIA_NOTCH_FREQ,
        "n_channels": n_channels,
        "ch_names": ch_names,
        "feature_names": feature_names,
        "train_subject_ids": train_subject_ids,
        "test_subject_ids": test_subject_ids,
        "inconclusive_low": DEMENTIA_INCONCLUSIVE_LOW,
        "inconclusive_high": DEMENTIA_INCONCLUSIVE_HIGH,
        "multiclass_min_confidence": DEMENTIA_MULTICLASS_MIN_CONFIDENCE,
    }

    resolved_path = (
        Path(model_path)
        if model_path is not None
        else get_dementia_model_path(mode=mode, model_type=model_type, montage=montage)
    )
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, resolved_path)
    return bundle


def resolve_existing_dementia_model_path(
    mode: str = "binary",
    model_type: str = "logreg",
    montage: str = "full",
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Resolve models/dementia_<mode>_<model>[_8ch].joblib safely."""
    candidate = get_dementia_model_path(
        mode=mode, model_type=model_type, montage=montage, models_dir=models_dir
    )
    if candidate.exists() or montage == "8ch":
        return candidate
    if DEMENTIA_MODEL_PATH.exists():
        return DEMENTIA_MODEL_PATH
    return candidate


def evaluate_dementia_model(
    processed_dir: Path | None = None,
    model_path: Path | None = None,
    mode: str = "binary",
    model_type: str = "logreg",
    montage: str = "full",
) -> dict[str, Any]:
    """Evaluate saved dementia model strictly on its held-out test subjects."""
    resolved_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_dementia_processed_dir(montage)
    )
    resolved_path = (
        Path(model_path)
        if model_path is not None
        else resolve_existing_dementia_model_path(
            mode=mode, model_type=model_type, montage=montage
        )
    )
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Trained dementia model not found at {resolved_path}. "
            f"Run --task dementia --train --mode {mode} --model {model_type} --montage {montage} first."
        )

    bundle = joblib.load(resolved_path)
    clf = bundle["model"]
    bundle_mode = str(bundle["mode"])
    class_names: list[str] = list(bundle["class_names"])
    test_subject_ids: list[str] = list(bundle["test_subject_ids"])
    train_subject_ids: set[str] = set(bundle.get("train_subject_ids", []))

    if not train_subject_ids.isdisjoint(set(test_subject_ids)):
        raise AssertionError("Subject overlap detected in saved model metadata!")

    dataset = load_dementia_dataset(processed_dir=resolved_dir, mode=bundle_mode)
    x_feat: np.ndarray = dataset["X_feat"]  # type: ignore[assignment]
    y_all: np.ndarray = dataset["y"]  # type: ignore[assignment]
    groups: np.ndarray = dataset["groups"]  # type: ignore[assignment]

    test_mask = np.isin(groups, test_subject_ids)
    if not np.any(test_mask):
        raise RuntimeError(
            f"None of the held-out test subjects {test_subject_ids} found in {resolved_dir}."
        )

    raw_probs = clf.predict_proba(x_feat[test_mask])
    aligned = _align_proba_columns(raw_probs, clf.classes_, len(class_names))

    metrics = compute_dementia_metrics(
        y_win=y_all[test_mask],
        probs_win=aligned,
        groups_win=groups[test_mask],
        mode=bundle_mode,
        class_names=class_names,
    )
    metrics["model_type"] = str(bundle.get("model_type", model_type))
    metrics["model_path"] = str(resolved_path)
    metrics["montage"] = str(bundle.get("montage", montage))
    return metrics
