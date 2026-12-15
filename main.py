"""CLI entry point for EEG seizure & resting-state dementia pipelines."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from scripts.download_dementia import download_on004504
from scripts.generate_sample_data import (
    generate_sample_dataset,
    generate_synthetic_dementia_window,
    generate_synthetic_window,
)
from src.config import (
    ALL_SUBJECTS,
    DEMENTIA_CHANNELS_10_20,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_TARGET_FS,
    HEADSET_8CH_ELECTRODES,
    NATIVE_FS,
    NOTCH_FREQ,
    RAW_CHBMIT_DIR,
    RAW_ON004504_DIR,
    RECOMMENDED_THRESHOLD,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    WINDOW_SEC,
)
from src.data_loader import (
    get_seizure_model_path,
    get_seizure_processed_dir,
    load_processed_subject_details,
    preprocess_subjects,
)
from src.dementia_inference import (
    classify_dementia_multiclass,
    classify_dementia_probability,
    clear_dementia_model_cache,
    load_dementia_model_bundle,
    predict_dementia_window,
)
from src.dementia_loader import (
    get_dementia_live_clips_path,
    get_dementia_processed_dir,
    preprocess_dementia_subjects,
)
from src.dementia_model import (
    evaluate_dementia_model,
    get_dementia_model_path,
    run_dementia_cv,
    train_dementia_model,
)
from src.inference import (
    StreamingSeizureDetector,
    clear_model_cache,
    load_model_bundle,
)
from src.model import evaluate_model, run_loso_cv, train_model
from src.montage import referential_8ch_to_seizure_bipolar


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EEG Based Brain Activity Analysis Using Artificial Intelligence"
    )
    parser.add_argument(
        "--task",
        choices=["seizure", "dementia", "all"],
        default="seizure",
        help="Pipeline task: 'seizure' (default), 'dementia', or 'all' (for --benchmark-8ch).",
    )
    parser.add_argument(
        "--montage",
        choices=["full", "8ch"],
        default="full",
        help="Channel montage: 'full' (18-ch seizure / 19-ch dementia, default) or '8ch' headset.",
    )
    parser.add_argument(
        "--mode",
        choices=["binary", "multiclass"],
        default="binary",
        help="Dementia classification mode: binary (AD vs CN) or multiclass (CN/AD/FTD).",
    )
    parser.add_argument(
        "--model",
        choices=["rf", "logreg", "compare"],
        default="logreg",
        help="Dementia classifier family: 'logreg' (default), 'rf', or 'compare' (for --cv).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional subject count limit for dementia download/preprocess.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download dataset for the selected task (dementia on004504).",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic processed .npz data for seizure smoke testing.",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Stream-preprocess raw recordings into compact feature matrices.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train model for the selected task.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate trained model on held-out test subject(s).",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="Run 5-fold StratifiedGroupKFold subject-level CV (dementia task).",
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Run Leave-One-Subject-Out continuous/subject-level cross-validation.",
    )
    parser.add_argument(
        "--benchmark-8ch",
        action="store_true",
        help="Run side-by-side Full vs. 8-Channel headset benchmark for seizure and dementia.",
    )
    parser.add_argument(
        "--include-multiclass",
        action="store_true",
        help="Include 3-class dementia CV inside --benchmark-8ch.",
    )
    parser.add_argument(
        "--simulate-live",
        action="store_true",
        help="Stream raw EEG windows through the live prediction pipeline.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force --simulate-live to use synthetic EEG waveforms.",
    )
    parser.add_argument(
        "--notch-freq",
        type=float,
        default=None,
        help="Mains notch frequency in Hz (default: 60 Hz for seizure, 50 Hz for dementia).",
    )
    return parser


def _run_seizure_evaluate(montage: str) -> None:
    metrics = evaluate_model(
        test_subjects=TEST_SUBJECTS,
        processed_dir=get_seizure_processed_dir(montage),
        model_path=get_seizure_model_path(montage),
        montage=montage,
    )
    print(
        f"[evaluate:{montage}] Held-out subjects: "
        f"{', '.join(metrics['test_subjects'])} "
        f"({metrics['n_windows']} windows: "
        f"{metrics['n_seizure_windows']} seizure, "
        f"{metrics['n_non_seizure_windows']} non-seizure)"
    )
    print(
        f"  Smoothing: {metrics['smooth_window']}-window moving avg, "
        f"min_consecutive={metrics['min_consecutive']} ({metrics['min_consecutive'] * 2}s), "
        f"refractory={metrics['refractory_sec']:.0f}s"
    )
    print(f"  Operating Threshold:        {metrics['recommended_threshold']:.2f}")
    print(f"  Window ROC-AUC (raw):       {metrics['roc_auc']:.4f}")
    print(f"  Window ROC-AUC (smoothed):  {metrics['smoothed_roc_auc']:.4f}")
    print(f"  Window Sensitivity:         {metrics['window_sensitivity']:.4f}")
    print(
        f"  Event Sensitivity:          {metrics['event_sensitivity']:.4f} "
        f"({metrics['detected_seizures']}/{metrics['total_seizures']} seizures detected)"
    )
    print(
        f"  Smoothed False Alarms / Hr: {metrics['smoothed_false_alarms_per_hour']:.4f} "
        f"({metrics['false_alarm_events']} alarm events over "
        f"{metrics['evaluated_non_seizure_hours']:.4f} non-seizure hrs)"
    )

    print("\n  Threshold Sweep (5-window MA, 4-window confirm, 30s cooldown):")
    print("  Thr   | Win Sens | Event Sens       | FA Events | Smoothed FA/Hr")
    print("  ------+----------+------------------+-----------+---------------")
    for row in metrics["sweep_results"]:
        tags = []
        if np.isclose(row["threshold"], metrics["recommended_threshold"]):
            tags.append("default")
        if np.isclose(row["threshold"], metrics["best_sweep_threshold"]):
            tags.append("recommended")
        suffix = f"  <-- {', '.join(tags)}" if tags else ""
        ev_str = f"{row['detected_seizures']}/{row['total_seizures']} ({row['event_sensitivity']:.2f})"
        print(
            f"  {row['threshold']:.2f}  | "
            f"{row['window_sensitivity']:.4f}   | "
            f"{ev_str:<16} | "
            f"{row['false_alarm_events']:<9} | "
            f"{row['smoothed_false_alarms_per_hour']:.4f}{suffix}"
        )
    print(
        f"  (Auto-recommended threshold from sweep: {metrics['best_sweep_threshold']:.2f})"
    )


def _run_seizure_loso(montage: str) -> None:
    report = run_loso_cv(
        subjects=ALL_SUBJECTS,
        processed_dir=get_seizure_processed_dir(montage),
        threshold=RECOMMENDED_THRESHOLD,
        montage=montage,
    )
    print(
        f"[loso:{montage}] 5-Subject Leave-One-Subject-Out CV "
        f"(fixed thr={report['threshold']:.2f}, "
        f"{report['smooth_window']}-win MA, "
        f"min_consec={report['min_consecutive']}, "
        f"refractory={report['refractory_sec']:.0f}s):"
    )
    print("  Subject | Raw AUC | Smooth AUC | Event Sens (det/tot) | FA Events | FA/Hr")
    print("  --------+---------+------------+----------------------+-----------+-------")
    for fold in report["folds"]:
        ev_str = (
            f"{fold['event_sensitivity']:.2f} "
            f"({fold['detected_seizures']}/{fold['total_seizures']})"
        )
        print(
            f"  {fold['subject']:<7} | "
            f"{fold['roc_auc']:.4f}  | "
            f"{fold['smoothed_roc_auc']:.4f}     | "
            f"{ev_str:<20} | "
            f"{fold['false_alarm_events']:<9} | "
            f"{fold['smoothed_false_alarms_per_hour']:.4f}"
        )
    print("  --------+---------+------------+----------------------+-----------+-------")
    overall_ev = (
        f"{report['pooled_event_sensitivity']:.2f} "
        f"({report['total_detected_seizures']}/{report['total_seizures']})"
    )
    print(
        f"  Overall | "
        f"{report['mean_raw_auc']:.4f}  | "
        f"{report['mean_smooth_auc']:.4f}     | "
        f"{overall_ev:<20} | "
        f"{report['total_false_alarm_events']:<9} | "
        f"{report['overall_false_alarms_per_hour']:.4f}"
    )


def _run_seizure_simulate_live(
    montage: str, use_synthetic: bool, notch_freq: float
) -> None:
    model_path = get_seizure_model_path(montage)
    bundle = load_model_bundle(model_path)
    detector = StreamingSeizureDetector(model_bundle=bundle)
    threshold = detector.smoother.threshold
    min_consec = detector.smoother.min_consecutive

    test_subject = TEST_SUBJECTS[0]
    processed_dir = get_seizure_processed_dir(montage)
    test_npz = processed_dir / f"{test_subject}.npz"

    if not use_synthetic and test_npz.exists():
        details = load_processed_subject_details(test_subject, processed_dir=processed_dir)
        live_clip: dict[str, object] | None = details["live_clip"]  # type: ignore[assignment]
        if live_clip is not None:
            raw_clip: np.ndarray = live_clip["X"]  # type: ignore[assignment]
            y_clip: np.ndarray = live_clip["y"]  # type: ignore[assignment]
            clip_fs = float(live_clip["fs"])  # type: ignore[arg-type]
            rec_ids: np.ndarray = live_clip["recording_ids"]  # type: ignore[assignment]
            timestamps: np.ndarray = live_clip["timestamps"]  # type: ignore[assignment]
            warmup: np.ndarray | None = live_clip.get("warmup_log_rms")  # type: ignore[assignment]

            warmup_len = 0
            if warmup is not None and len(warmup) > 0:
                detector.seed_baseline(warmup)
                warmup_len = len(warmup)

            print(
                f"[simulate-live:{montage}] Streaming {len(raw_clip)} raw {clip_fs:.0f} Hz EEG windows "
                f"from {test_npz} ({rec_ids[0]}, warmup={warmup_len} windows, "
                f"thr={threshold:.2f}, min_consec={min_consec})"
            )
            prev_rec: str | None = None
            prev_ts: float | None = None

            for step in range(len(raw_clip)):
                cur_rec = str(rec_ids[step])
                cur_ts = float(timestamps[step])
                if prev_rec is not None and (
                    cur_rec != prev_rec
                    or (prev_ts is not None and (cur_ts - prev_ts) > (WINDOW_SEC + 1e-6))
                ):
                    detector.reset()
                prev_rec = cur_rec
                prev_ts = cur_ts

                res = detector.process_window(
                    raw_clip[step],
                    fs=clip_fs,
                    notch_freq=notch_freq,
                )
                truth = "Seizure" if y_clip[step] == 1 else "Normal"
                print(
                    f"  Win {step + 1:02d} | {cur_rec} @ {cur_ts:6.1f}s | "
                    f"Truth: {truth:<7} | "
                    f"Raw P={res['raw_probability']:.4f} | "
                    f"Smooth P={res['smoothed_probability']:.4f} | "
                    f"State: {res['state']}"
                )
            return

    reason = "--synthetic flag passed" if use_synthetic else f"{test_npz} live clip missing"
    print(
        f"[simulate-live:{montage}] Streaming 28 synthetic 2s EEG windows at 256 Hz "
        f"(thr={threshold:.2f}, min_consec={min_consec}; {reason})..."
    )
    stream_pattern = [False] * 8 + [True] * 12 + [False] * 8
    for step, is_seizure in enumerate(stream_pattern, start=1):
        if montage == "8ch":
            raw_8ch = generate_synthetic_window(
                is_seizure=is_seizure,
                n_channels=len(HEADSET_8CH_ELECTRODES),
                fs=NATIVE_FS,
                seed=100 + step,
            )
            raw_window = referential_8ch_to_seizure_bipolar(raw_8ch)
        else:
            raw_window = generate_synthetic_window(
                is_seizure=is_seizure,
                fs=NATIVE_FS,
                seed=100 + step,
            )
        res = detector.process_window(
            raw_window,
            fs=NATIVE_FS,
            notch_freq=notch_freq,
        )
        truth = "Seizure" if is_seizure else "Normal"
        print(
            f"  Win {step:02d} | Truth: {truth:<7} | "
            f"Raw P={res['raw_probability']:.4f} | "
            f"Smooth P={res['smoothed_probability']:.4f} | "
            f"State: {res['state']}"
        )


def _fmt_metric(val: float) -> str:
    return "  -   " if np.isnan(val) else f"{val:.4f}"


def _print_dementia_metrics(title: str, metrics: dict[str, object]) -> None:
    mode = str(metrics["mode"])
    class_names: list[str] = list(metrics["class_names"])  # type: ignore[arg-type]
    cm = metrics["confusion_matrix"]
    recalls: dict[str, float] = metrics["per_class_recall"]  # type: ignore[assignment]
    recall_str = ", ".join(f"{cls}={recalls[cls]:.3f}" for cls in class_names)

    print(
        f"[{title}] Mode={mode} | {metrics['n_subjects']} subjects, "
        f"{metrics['n_windows']} clean 4s windows"
    )
    if mode == "binary":
        print(
            f"  Window-level  -> ROC-AUC: {_fmt_metric(float(metrics['window_roc_auc']))} | "
            f"Bal Acc: {_fmt_metric(float(metrics['window_balanced_accuracy']))} | "
            f"F1: {_fmt_metric(float(metrics['window_f1']))}"
        )
        print(
            f"  Subject-level -> ROC-AUC: {metrics['subject_roc_auc']:.4f} | "
            f"Acc: {metrics['subject_accuracy']:.4f} | "
            f"Bal Acc: {metrics['subject_balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['subject_macro_f1']:.4f} | "
            f"Recall ({recall_str})"
        )
    else:
        print(
            f"  Window-level  -> OVR AUC: {_fmt_metric(float(metrics['window_roc_auc']))} | "
            f"Bal Acc: {_fmt_metric(float(metrics['window_balanced_accuracy']))} | "
            f"Macro F1: {_fmt_metric(float(metrics['window_macro_f1']))}"
        )
        print(
            f"  Subject-level -> OVR AUC: {metrics['subject_roc_auc']:.4f} | "
            f"Acc: {metrics['subject_accuracy']:.4f} | "
            f"Bal Acc: {metrics['subject_balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['subject_macro_f1']:.4f} | "
            f"Recall ({recall_str})"
        )

    print(f"  Subject Confusion Matrix (rows=true, cols=pred {class_names}):")
    for idx, row in enumerate(cm):  # type: ignore[arg-type]
        print(f"    {class_names[idx]:<4}: {list(map(int, row))}")


def _print_dementia_comparison(report: dict[str, object]) -> None:
    mode = str(report["mode"])
    montage = str(report.get("montage", "full"))
    class_names: list[str] = list(report["class_names"])  # type: ignore[arg-type]
    results: list[dict[str, object]] = list(report["results"])  # type: ignore[arg-type]
    auc_col = "Subj OVR-AUC" if mode == "multiclass" else "Subj ROC-AUC"

    print(
        f"\n[dementia compare:{montage}] {report['cv_name']} | Mode={mode} | "
        f"{report['n_subjects']} subjects, {report['n_windows']} windows"
    )
    print(
        f"  Model                  | Win AUC | Win BalAcc | {auc_col} | "
        f"Subj Acc | Subj BalAcc | Subj Macro-F1"
    )
    print(
        "  -----------------------+---------+------------+--------------+"
        "----------+-------------+--------------"
    )
    for row in results:
        print(
            f"  {row['label']!s:<22} | "
            f"{_fmt_metric(float(row['window_roc_auc'])):<7} | "
            f"{_fmt_metric(float(row['window_balanced_accuracy'])):<10} | "
            f"{float(row['subject_roc_auc']):<12.4f} | "
            f"{float(row['subject_accuracy']):<8.4f} | "
            f"{float(row['subject_balanced_accuracy']):<11.4f} | "
            f"{float(row['subject_macro_f1']):.4f}"
        )

    for row in results:
        recalls: dict[str, float] = row["per_class_recall"]  # type: ignore[assignment]
        recall_str = ", ".join(f"{cls}={recalls[cls]:.3f}" for cls in class_names)
        print(f"\n  {row['label']} -> Per-class Recall ({recall_str})")
        if row.get("chosen_cs"):
            print(f"    Nested tuned L2 C per fold: {row['chosen_cs']}")
        print(f"    Subject Confusion Matrix {class_names}:")
        for idx, cm_row in enumerate(row["confusion_matrix"]):  # type: ignore[arg-type]
            print(f"      {class_names[idx]:<4}: {list(map(int, cm_row))}")


def _stream_dementia_session(
    session_name: str,
    windows: np.ndarray,
    fs: float,
    notch_freq: float,
    bundle: dict[str, object],
) -> None:
    mode = str(bundle.get("mode", "binary"))
    class_names: list[str] = list(bundle.get("class_names", ["CN", "AD"]))
    print(
        f"\n[dementia simulate-live] Session '{session_name}' "
        f"({len(windows)} x 4s windows @ {fs:.0f} Hz, mode={mode}):"
    )

    prob_rows: list[list[float]] = []
    for idx in range(len(windows)):
        res = predict_dementia_window(
            windows[idx],
            fs=fs,
            notch_freq=notch_freq,
            model_bundle=bundle,
        )
        proba_map: dict[str, float] = res["probabilities"]
        prob_rows.append([float(proba_map.get(cls, 0.0)) for cls in class_names])
        mean_vec = np.mean(prob_rows, axis=0)
        mean_map = {cls: float(mean_vec[i]) for i, cls in enumerate(class_names)}

        if mode == "binary":
            cum_ad = mean_map.get("AD", 0.0)
            state = classify_dementia_probability(cum_ad)
            print(
                f"  Win {idx + 1:02d} | Clean={res['is_clean']!s:<5} | "
                f"Win P(AD)={res['ad_probability']:.4f} | "
                f"Session Mean P(AD)={cum_ad:.4f} | State: {state}"
            )
        else:
            state = classify_dementia_multiclass(mean_map)
            prob_str = " ".join(f"P({c})={mean_map[c]:.3f}" for c in class_names)
            print(
                f"  Win {idx + 1:02d} | Clean={res['is_clean']!s:<5} | "
                f"Mean {prob_str} | State: {state}"
            )

    final_vec = np.mean(prob_rows, axis=0)
    final_map = {cls: float(final_vec[i]) for i, cls in enumerate(class_names)}
    if mode == "binary":
        final_ad = final_map.get("AD", 0.0)
        final_state = classify_dementia_probability(final_ad)
        print(
            f"  => Final Screening Result ({session_name}): "
            f"Mean P(AD)={final_ad:.4f} -> {final_state}"
        )
    else:
        final_state = classify_dementia_multiclass(final_map)
        final_str = ", ".join(f"P({c})={final_map[c]:.4f}" for c in class_names)
        print(
            f"  => Final Screening Result ({session_name}): "
            f"{final_str} -> {final_state}"
        )


def _run_dementia_simulate_live(
    mode: str,
    model_type: str,
    montage: str,
    use_synthetic: bool,
    notch_freq: float,
) -> None:
    resolved_model = "logreg" if model_type == "compare" else model_type
    bundle = load_dementia_model_bundle(
        mode=mode, model_type=resolved_model, montage=montage
    )
    bundle_mode = str(bundle.get("mode", mode))
    clips_path = get_dementia_live_clips_path(montage)

    if not use_synthetic and clips_path.exists():
        with np.load(clips_path, allow_pickle=False) as data:
            clip_fs = float(data["fs"])
            clip_specs = [
                ("cn_X", "cn_subject_id", "Real CN"),
                ("ad_X", "ad_subject_id", "Real AD"),
            ]
            if bundle_mode == "multiclass":
                clip_specs.append(("ftd_X", "ftd_subject_id", "Real FTD"))

            ran_any = False
            for x_key, id_key, prefix in clip_specs:
                if x_key in data:
                    sid = str(data[id_key]) if id_key in data else prefix
                    _stream_dementia_session(
                        f"{prefix} ({sid}, {montage})",
                        data[x_key][:30],
                        clip_fs,
                        notch_freq,
                        bundle,
                    )
                    ran_any = True
            if ran_any:
                return

    reason = "--synthetic flag passed" if use_synthetic else f"{clips_path} missing"
    n_ch = (
        len(HEADSET_8CH_ELECTRODES)
        if montage == "8ch"
        else len(DEMENTIA_CHANNELS_10_20)
    )
    print(f"[dementia simulate-live:{montage}] Using synthetic resting-state EEG ({reason})")
    sessions = [("Synthetic Healthy (CN)", "C", 500), ("Synthetic AD-like", "A", 600)]
    if bundle_mode == "multiclass":
        sessions.append(("Synthetic FTD-like", "F", 700))

    for title, grp, seed_base in sessions:
        wins = np.stack(
            [
                generate_synthetic_dementia_window(
                    grp, n_channels=n_ch, fs=DEMENTIA_TARGET_FS, seed=seed_base + i
                )
                for i in range(15)
            ],
            axis=0,
        )
        _stream_dementia_session(
            f"{title} ({montage})", wins, DEMENTIA_TARGET_FS, notch_freq, bundle
        )


def _print_benchmark_section(
    title: str,
    rows: list[tuple[str, float, float, str]],
) -> None:
    print(f"\n  [{title}]")
    print("  Metric                    | Full       | 8-Ch       | Delta (8ch - Full)")
    print("  --------------------------+------------+------------+-------------------")
    for label, full_val, ch8_val, fmt in rows:
        delta = ch8_val - full_val
        sign = "+" if delta >= 0 else ""
        full_s = format(full_val, fmt)
        ch8_s = format(ch8_val, fmt)
        delta_s = f"{sign}{format(delta, fmt)}"
        print(f"  {label:<25} | {full_s:<10} | {ch8_s:<10} | {delta_s}")


def _run_benchmark_8ch(include_multiclass: bool) -> int:
    print("[benchmark-8ch] Full Montage (18/19-ch) vs. 8-Channel Headset Comparison")

    # 1. Seizure 5-subject LOSO: Full (18-ch) vs 8-Ch
    try:
        sz_full = run_loso_cv(
            subjects=ALL_SUBJECTS,
            processed_dir=get_seizure_processed_dir("full"),
            threshold=RECOMMENDED_THRESHOLD,
            montage="full",
        )
        sz_8ch = run_loso_cv(
            subjects=ALL_SUBJECTS,
            processed_dir=get_seizure_processed_dir("8ch"),
            threshold=RECOMMENDED_THRESHOLD,
            montage="8ch",
        )
        _print_benchmark_section(
            f"Seizure 5-Subject LOSO (18-ch vs 8-ch, fixed thr={RECOMMENDED_THRESHOLD:.2f})",
            [
                (
                    "Mean Raw AUC",
                    float(sz_full["mean_raw_auc"]),
                    float(sz_8ch["mean_raw_auc"]),
                    ".4f",
                ),
                (
                    "Mean Smooth AUC",
                    float(sz_full["mean_smooth_auc"]),
                    float(sz_8ch["mean_smooth_auc"]),
                    ".4f",
                ),
                (
                    "Pooled Event Sensitivity",
                    float(sz_full["pooled_event_sensitivity"]),
                    float(sz_8ch["pooled_event_sensitivity"]),
                    ".4f",
                ),
                (
                    "Overall FA / Hour",
                    float(sz_full["overall_false_alarms_per_hour"]),
                    float(sz_8ch["overall_false_alarms_per_hour"]),
                    ".4f",
                ),
            ],
        )
    except FileNotFoundError as exc:
        print(f"\n  [Seizure LOSO skipped] {exc}")

    # 2. Dementia 5-fold Subject CV (binary, rf): Full (19-ch) vs 8-Ch
    try:
        dem_full = run_dementia_cv(
            processed_dir=get_dementia_processed_dir("full"),
            mode="binary",
            model_type="rf",
            montage="full",
        )
        dem_8ch = run_dementia_cv(
            processed_dir=get_dementia_processed_dir("8ch"),
            mode="binary",
            model_type="rf",
            montage="8ch",
        )
        _print_benchmark_section(
            "Dementia Binary 5-Fold Subject CV (RF, 19-ch vs 8-ch)",
            [
                (
                    "Subject ROC-AUC",
                    float(dem_full["subject_roc_auc"]),
                    float(dem_8ch["subject_roc_auc"]),
                    ".4f",
                ),
                (
                    "Subject Accuracy",
                    float(dem_full["subject_accuracy"]),
                    float(dem_8ch["subject_accuracy"]),
                    ".4f",
                ),
                (
                    "Subject Balanced Acc",
                    float(dem_full["subject_balanced_accuracy"]),
                    float(dem_8ch["subject_balanced_accuracy"]),
                    ".4f",
                ),
                (
                    "Subject Macro-F1",
                    float(dem_full["subject_macro_f1"]),
                    float(dem_8ch["subject_macro_f1"]),
                    ".4f",
                ),
            ],
        )
    except FileNotFoundError as exc:
        print(f"\n  [Dementia Binary CV skipped] {exc}")

    # 3. Optional 3-class Dementia CV
    if include_multiclass:
        for m_type, m_label in (("rf", "RF"), ("logreg", "L2 LogReg")):
            try:
                mc_full = run_dementia_cv(
                    processed_dir=get_dementia_processed_dir("full"),
                    mode="multiclass",
                    model_type=m_type,
                    montage="full",
                )
                mc_8ch = run_dementia_cv(
                    processed_dir=get_dementia_processed_dir("8ch"),
                    mode="multiclass",
                    model_type=m_type,
                    montage="8ch",
                )
                _print_benchmark_section(
                    f"Dementia 3-Class 5-Fold Subject CV ({m_label}, 19-ch vs 8-ch)",
                    [
                        (
                            "Subject OVR Macro-AUC",
                            float(mc_full["subject_roc_auc"]),
                            float(mc_8ch["subject_roc_auc"]),
                            ".4f",
                        ),
                        (
                            "Subject Accuracy",
                            float(mc_full["subject_accuracy"]),
                            float(mc_8ch["subject_accuracy"]),
                            ".4f",
                        ),
                        (
                            "Subject Balanced Acc",
                            float(mc_full["subject_balanced_accuracy"]),
                            float(mc_8ch["subject_balanced_accuracy"]),
                            ".4f",
                        ),
                        (
                            "Subject Macro-F1",
                            float(mc_full["subject_macro_f1"]),
                            float(mc_8ch["subject_macro_f1"]),
                            ".4f",
                        ),
                    ],
                )
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"\n  [Dementia Multiclass ({m_label}) skipped] {exc}")

    return 0


def _run_seizure_task(args: argparse.Namespace, notch_freq: float) -> int:
    montage = args.montage
    processed_dir = get_seizure_processed_dir(montage)
    model_path = get_seizure_model_path(montage)

    if args.generate_sample:
        saved_paths = generate_sample_dataset(
            processed_dir=processed_dir, montage=montage
        )
        print(
            f"[generate-sample:{montage}] Created {len(saved_paths)} synthetic subject files:"
        )
        for path in saved_paths:
            print(f"  - {path}")

    if args.preprocess:
        saved_paths = preprocess_subjects(
            subjects=ALL_SUBJECTS,
            train_subjects=TRAIN_SUBJECTS,
            raw_dir=RAW_CHBMIT_DIR,
            processed_dir=processed_dir,
            notch_freq=notch_freq,
            montage=montage,
        )
        print(
            f"[preprocess:{montage}] Saved {len(saved_paths)} compact feature files to {processed_dir}."
        )

    if args.train:
        bundle = train_model(
            train_subjects=TRAIN_SUBJECTS,
            processed_dir=processed_dir,
            model_path=model_path,
            montage=montage,
        )
        clear_model_cache()
        print(
            f"[train:{montage}] Saved {bundle['model_name']} ({bundle['n_channels']} channels, "
            f"recommended_threshold={bundle['recommended_threshold']:.2f}) "
            f"to {model_path}"
        )

    if args.evaluate:
        _run_seizure_evaluate(montage)

    if args.loso:
        _run_seizure_loso(montage)

    if args.simulate_live:
        _run_seizure_simulate_live(
            montage=montage, use_synthetic=args.synthetic, notch_freq=notch_freq
        )

    return 0


def _run_dementia_task(args: argparse.Namespace, notch_freq: float) -> int:
    montage = args.montage
    processed_dir = get_dementia_processed_dir(montage)
    live_clips_path = get_dementia_live_clips_path(montage)

    if args.download:
        download_on004504(
            mode=args.mode,
            limit=args.limit,
            output_dir=RAW_ON004504_DIR,
        )

    if args.preprocess:
        saved = preprocess_dementia_subjects(
            raw_dir=RAW_ON004504_DIR,
            processed_dir=processed_dir,
            mode=args.mode,
            limit=args.limit,
            notch_freq=notch_freq,
            live_clips_path=live_clips_path,
            montage=montage,
        )
        print(
            f"[dementia preprocess:{montage}] Saved {len(saved)} subject files to {processed_dir}"
        )

    if args.cv:
        report = run_dementia_cv(
            processed_dir=processed_dir,
            mode=args.mode,
            model_type=args.model,
            loso=False,
            montage=montage,
        )
        if report.get("is_comparison"):
            _print_dementia_comparison(report)
        else:
            _print_dementia_metrics(
                f"dementia {report['cv_name']} ({report['label']}, {montage})", report
            )

    if args.loso:
        report = run_dementia_cv(
            processed_dir=processed_dir,
            mode=args.mode,
            model_type=args.model,
            loso=True,
            montage=montage,
        )
        if report.get("is_comparison"):
            _print_dementia_comparison(report)
        else:
            _print_dementia_metrics(
                f"dementia {report['cv_name']} ({report['label']}, {montage})", report
            )

    if args.train:
        train_models = ["rf", "logreg"] if args.model == "compare" else [args.model]
        for m_type in train_models:
            out_path = get_dementia_model_path(
                mode=args.mode, model_type=m_type, montage=montage
            )
            bundle = train_dementia_model(
                processed_dir=processed_dir,
                model_path=out_path,
                mode=args.mode,
                model_type=m_type,
                montage=montage,
            )
            clear_dementia_model_cache()
            c_info = (
                f", tuned_C={bundle['tuned_C']}"
                if bundle.get("tuned_C") is not None
                else ""
            )
            print(
                f"[dementia train:{montage}] Saved {bundle['model_name']} "
                f"(mode={bundle['mode']}{c_info}, "
                f"train_subjects={len(bundle['train_subject_ids'])}, "
                f"held_out_test_subjects={len(bundle['test_subject_ids'])}) "
                f"to {out_path}"
            )

    if args.evaluate:
        eval_models = ["rf", "logreg"] if args.model == "compare" else [args.model]
        for m_type in eval_models:
            metrics = evaluate_dementia_model(
                processed_dir=processed_dir,
                mode=args.mode,
                model_type=m_type,
                montage=montage,
            )
            _print_dementia_metrics(
                f"dementia evaluate ({m_type}, {montage}, held-out 20%)", metrics
            )

    if args.simulate_live:
        _run_dementia_simulate_live(
            mode=args.mode,
            model_type=args.model,
            montage=montage,
            use_synthetic=args.synthetic,
            notch_freq=notch_freq,
        )

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    has_action = any(
        [
            args.download,
            args.generate_sample,
            args.preprocess,
            args.train,
            args.evaluate,
            args.cv,
            args.loso,
            args.benchmark_8ch,
            args.simulate_live,
        ]
    )
    if not has_action:
        parser.print_help()
        return 0

    if args.benchmark_8ch:
        return _run_benchmark_8ch(include_multiclass=args.include_multiclass)

    if args.task == "all":
        parser.error("--task all is only valid with --benchmark-8ch.")

    default_notch = DEMENTIA_NOTCH_FREQ if args.task == "dementia" else NOTCH_FREQ
    notch_freq = float(args.notch_freq if args.notch_freq is not None else default_notch)

    if args.task == "dementia":
        return _run_dementia_task(args, notch_freq)
    return _run_seizure_task(args, notch_freq)


if __name__ == "__main__":
    sys.exit(main())
