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
    DEFAULT_MODEL_PATH,
    DEMENTIA_LIVE_CLIPS_PATH,
    DEMENTIA_MODEL_PATH,
    DEMENTIA_NOTCH_FREQ,
    DEMENTIA_PROCESSED_DIR,
    DEMENTIA_TARGET_FS,
    NATIVE_FS,
    NOTCH_FREQ,
    PROCESSED_DIR,
    RAW_CHBMIT_DIR,
    RAW_ON004504_DIR,
    RECOMMENDED_THRESHOLD,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    WINDOW_SEC,
)
from src.data_loader import (
    load_processed_subject_details,
    preprocess_subjects,
)
from src.dementia_inference import (
    classify_dementia_probability,
    clear_dementia_model_cache,
    load_dementia_model_bundle,
    predict_dementia_window,
)
from src.dementia_loader import preprocess_dementia_subjects
from src.dementia_model import (
    evaluate_dementia_model,
    run_dementia_cv,
    train_dementia_model,
)
from src.inference import (
    StreamingSeizureDetector,
    clear_model_cache,
    load_model_bundle,
)
from src.model import evaluate_model, run_loso_cv, train_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EEG Based Brain Activity Analysis Using Artificial Intelligence"
    )
    parser.add_argument(
        "--task",
        choices=["seizure", "dementia"],
        default="seizure",
        help="Pipeline task: 'seizure' (CHB-MIT, default) or 'dementia' (NEMAR on004504).",
    )
    parser.add_argument(
        "--mode",
        choices=["binary", "multiclass"],
        default="binary",
        help="Dementia classification mode: binary (AD vs CN) or multiclass (AD/FTD/CN).",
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


def _run_seizure_evaluate() -> None:
    metrics = evaluate_model(
        test_subjects=TEST_SUBJECTS,
        processed_dir=PROCESSED_DIR,
        model_path=DEFAULT_MODEL_PATH,
    )
    print(
        "[evaluate] Held-out subjects: "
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


def _run_seizure_loso() -> None:
    report = run_loso_cv(
        subjects=ALL_SUBJECTS,
        processed_dir=PROCESSED_DIR,
        threshold=RECOMMENDED_THRESHOLD,
    )
    print(
        f"[loso] 5-Subject Leave-One-Subject-Out CV "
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


def _run_seizure_simulate_live(use_synthetic: bool, notch_freq: float) -> None:
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    detector = StreamingSeizureDetector(model_bundle=bundle)
    threshold = detector.smoother.threshold
    min_consec = detector.smoother.min_consecutive

    test_subject = TEST_SUBJECTS[0]
    test_npz = PROCESSED_DIR / f"{test_subject}.npz"

    if not use_synthetic and test_npz.exists():
        details = load_processed_subject_details(test_subject, processed_dir=PROCESSED_DIR)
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
                f"[simulate-live] Streaming {len(raw_clip)} raw {clip_fs:.0f} Hz EEG windows "
                f"from {test_npz.name} ({rec_ids[0]}, warmup={warmup_len} windows, "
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

    reason = "--synthetic flag passed" if use_synthetic else f"{test_npz.name} live clip missing"
    print(
        f"[simulate-live] Streaming 28 synthetic 2s EEG windows at 256 Hz "
        f"(thr={threshold:.2f}, min_consec={min_consec}; {reason})..."
    )
    stream_pattern = [False] * 8 + [True] * 12 + [False] * 8
    for step, is_seizure in enumerate(stream_pattern, start=1):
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


def _print_dementia_metrics(title: str, metrics: dict[str, object]) -> None:
    mode = str(metrics["mode"])
    class_names: list[str] = list(metrics["class_names"])  # type: ignore[arg-type]
    cm = metrics["confusion_matrix"]
    print(
        f"[{title}] Mode={mode} | {metrics['n_subjects']} subjects, "
        f"{metrics['n_windows']} clean 4s windows"
    )
    if mode == "binary":
        print(
            f"  Window-level  -> ROC-AUC: {metrics['window_roc_auc']:.4f} | "
            f"Bal Acc: {metrics['window_balanced_accuracy']:.4f} | "
            f"F1: {metrics['window_f1']:.4f}"
        )
        print(
            f"  Subject-level -> ROC-AUC: {metrics['subject_roc_auc']:.4f} | "
            f"Bal Acc: {metrics['subject_balanced_accuracy']:.4f} | "
            f"Sens (AD): {metrics['subject_sensitivity']:.4f} | "
            f"Spec (CN): {metrics['subject_specificity']:.4f} | "
            f"F1: {metrics['subject_f1']:.4f}"
        )
    else:
        print(
            f"  Window-level  -> Macro F1: {metrics['window_macro_f1']:.4f} | "
            f"Bal Acc: {metrics['window_balanced_accuracy']:.4f}"
        )
        print(
            f"  Subject-level -> Macro F1: {metrics['subject_macro_f1']:.4f} | "
            f"Bal Acc: {metrics['subject_balanced_accuracy']:.4f}"
        )

    print(f"  Subject Confusion Matrix (rows=true, cols=pred {class_names}):")
    for idx, row in enumerate(cm):  # type: ignore[arg-type]
        print(f"    {class_names[idx]:<4}: {list(map(int, row))}")


def _stream_dementia_session(
    session_name: str,
    windows: np.ndarray,
    fs: float,
    notch_freq: float,
    bundle: dict[str, object],
) -> None:
    print(
        f"\n[dementia simulate-live] Session '{session_name}' "
        f"({len(windows)} x 4s windows @ {fs:.0f} Hz):"
    )
    probs: list[float] = []
    for idx in range(len(windows)):
        res = predict_dementia_window(
            windows[idx],
            fs=fs,
            notch_freq=notch_freq,
            model_bundle=bundle,
        )
        probs.append(float(res["ad_probability"]))
        cum_mean = float(np.mean(probs))
        state = classify_dementia_probability(cum_mean)
        print(
            f"  Win {idx + 1:02d} | Clean={res['is_clean']!s:<5} | "
            f"Win P(AD)={res['ad_probability']:.4f} | "
            f"Session Mean P(AD)={cum_mean:.4f} | State: {state}"
        )
    final_mean = float(np.mean(probs))
    final_state = classify_dementia_probability(final_mean)
    print(
        f"  => Final Screening Result ({session_name}): "
        f"Mean P(AD)={final_mean:.4f} -> {final_state}"
    )


def _run_dementia_simulate_live(use_synthetic: bool, notch_freq: float) -> None:
    bundle = load_dementia_model_bundle(DEMENTIA_MODEL_PATH)
    clips_path = DEMENTIA_LIVE_CLIPS_PATH

    if not use_synthetic and clips_path.exists():
        with np.load(clips_path, allow_pickle=False) as data:
            clip_fs = float(data["fs"])
            ran_any = False
            if "cn_X" in data:
                sid = str(data["cn_subject_id"]) if "cn_subject_id" in data else "CN"
                _stream_dementia_session(
                    f"Real CN ({sid})", data["cn_X"], clip_fs, notch_freq, bundle
                )
                ran_any = True
            if "ad_X" in data:
                sid = str(data["ad_subject_id"]) if "ad_subject_id" in data else "AD"
                _stream_dementia_session(
                    f"Real AD ({sid})", data["ad_X"], clip_fs, notch_freq, bundle
                )
                ran_any = True
            if ran_any:
                return

    reason = "--synthetic flag passed" if use_synthetic else f"{clips_path.name} missing"
    print(f"[dementia simulate-live] Using synthetic resting-state EEG ({reason})")
    cn_wins = np.stack(
        [
            generate_synthetic_dementia_window("C", fs=DEMENTIA_TARGET_FS, seed=500 + i)
            for i in range(15)
        ],
        axis=0,
    )
    ad_wins = np.stack(
        [
            generate_synthetic_dementia_window("A", fs=DEMENTIA_TARGET_FS, seed=600 + i)
            for i in range(15)
        ],
        axis=0,
    )
    _stream_dementia_session("Synthetic Healthy (CN)", cn_wins, DEMENTIA_TARGET_FS, notch_freq, bundle)
    _stream_dementia_session("Synthetic AD-like", ad_wins, DEMENTIA_TARGET_FS, notch_freq, bundle)


def _run_seizure_task(args: argparse.Namespace, notch_freq: float) -> int:
    if args.generate_sample:
        saved_paths = generate_sample_dataset(processed_dir=PROCESSED_DIR)
        print(f"[generate-sample] Created {len(saved_paths)} synthetic subject files:")
        for path in saved_paths:
            print(f"  - {path}")

    if args.preprocess:
        saved_paths = preprocess_subjects(
            subjects=ALL_SUBJECTS,
            train_subjects=TRAIN_SUBJECTS,
            raw_dir=RAW_CHBMIT_DIR,
            processed_dir=PROCESSED_DIR,
            notch_freq=notch_freq,
        )
        print(f"[preprocess] Saved {len(saved_paths)} compact feature files.")

    if args.train:
        bundle = train_model(
            train_subjects=TRAIN_SUBJECTS,
            processed_dir=PROCESSED_DIR,
            model_path=DEFAULT_MODEL_PATH,
        )
        clear_model_cache()
        print(
            f"[train] Saved {bundle['model_name']} ({bundle['n_channels']} channels, "
            f"recommended_threshold={bundle['recommended_threshold']:.2f}) "
            f"to {DEFAULT_MODEL_PATH}"
        )

    if args.evaluate:
        _run_seizure_evaluate()

    if args.loso:
        _run_seizure_loso()

    if args.simulate_live:
        _run_seizure_simulate_live(use_synthetic=args.synthetic, notch_freq=notch_freq)

    return 0


def _run_dementia_task(args: argparse.Namespace, notch_freq: float) -> int:
    if args.download:
        download_on004504(
            mode=args.mode,
            limit=args.limit,
            output_dir=RAW_ON004504_DIR,
        )

    if args.preprocess:
        saved = preprocess_dementia_subjects(
            raw_dir=RAW_ON004504_DIR,
            processed_dir=DEMENTIA_PROCESSED_DIR,
            mode=args.mode,
            limit=args.limit,
            notch_freq=notch_freq,
            live_clips_path=DEMENTIA_LIVE_CLIPS_PATH,
        )
        print(
            f"[dementia preprocess] Saved {len(saved)} subject files to {DEMENTIA_PROCESSED_DIR}"
        )

    if args.cv:
        metrics = run_dementia_cv(
            processed_dir=DEMENTIA_PROCESSED_DIR,
            mode=args.mode,
            loso=False,
        )
        _print_dementia_metrics(f"dementia {metrics['cv_name']}", metrics)

    if args.loso:
        metrics = run_dementia_cv(
            processed_dir=DEMENTIA_PROCESSED_DIR,
            mode=args.mode,
            loso=True,
        )
        _print_dementia_metrics(f"dementia {metrics['cv_name']}", metrics)

    if args.train:
        bundle = train_dementia_model(
            processed_dir=DEMENTIA_PROCESSED_DIR,
            model_path=DEMENTIA_MODEL_PATH,
            mode=args.mode,
        )
        clear_dementia_model_cache()
        print(
            f"[dementia train] Saved {bundle['model_name']} (mode={bundle['mode']}, "
            f"train_subjects={len(bundle['train_subject_ids'])}, "
            f"held_out_test_subjects={len(bundle['test_subject_ids'])}) "
            f"to {DEMENTIA_MODEL_PATH}"
        )

    if args.evaluate:
        metrics = evaluate_dementia_model(
            processed_dir=DEMENTIA_PROCESSED_DIR,
            model_path=DEMENTIA_MODEL_PATH,
        )
        _print_dementia_metrics("dementia evaluate (held-out 20%)", metrics)

    if args.simulate_live:
        _run_dementia_simulate_live(use_synthetic=args.synthetic, notch_freq=notch_freq)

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
            args.simulate_live,
        ]
    )
    if not has_action:
        parser.print_help()
        return 0

    default_notch = DEMENTIA_NOTCH_FREQ if args.task == "dementia" else NOTCH_FREQ
    notch_freq = float(args.notch_freq if args.notch_freq is not None else default_notch)

    if args.task == "dementia":
        return _run_dementia_task(args, notch_freq)
    return _run_seizure_task(args, notch_freq)


if __name__ == "__main__":
    sys.exit(main())
