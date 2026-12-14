"""CLI entry point for EEG seizure screening pipeline."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from scripts.generate_sample_data import (
    generate_sample_dataset,
    generate_synthetic_window,
)
from src.config import (
    ALL_SUBJECTS,
    DEFAULT_MODEL_PATH,
    INCONCLUSIVE_LOW,
    MIN_CONSECUTIVE_WINDOWS,
    NATIVE_FS,
    NOTCH_FREQ,
    PROCESSED_DIR,
    RAW_CHBMIT_DIR,
    RECOMMENDED_THRESHOLD,
    SMOOTH_WINDOW,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    WINDOW_SEC,
)
from src.data_loader import (
    load_processed_subject_details,
    preprocess_subjects,
)
from src.inference import (
    TemporalSmoother,
    clear_model_cache,
    load_model_bundle,
    predict_window,
)
from src.model import evaluate_model, run_loso_cv, train_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EEG Based Brain Activity Analysis Using Artificial Intelligence"
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic processed .npz data for smoke testing.",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Stream-preprocess raw CHB-MIT EDF recordings into compact feature matrices.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train calibrated Random Forest on 4 training subjects (chb01-chb05).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate trained model on continuous held-out test subject (chb08).",
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Run 5-subject Leave-One-Subject-Out (LOSO) continuous cross-validation.",
    )
    parser.add_argument(
        "--simulate-live",
        action="store_true",
        help="Stream real raw EEG waveforms from chb08.npz live clip through predict_window().",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force --simulate-live to use synthetic EEG windows instead of chb08.npz.",
    )
    parser.add_argument(
        "--notch-freq",
        type=float,
        default=NOTCH_FREQ,
        help="Mains notch filter frequency in Hz (60.0 for CHB-MIT, 50.0 for 50 Hz regions).",
    )
    return parser


def _run_evaluate() -> None:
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


def _run_loso() -> None:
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


def _run_simulate_live(use_synthetic: bool, notch_freq: float) -> None:
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    threshold = float(bundle.get("recommended_threshold", RECOMMENDED_THRESHOLD))
    low_thr = float(bundle.get("inconclusive_low", INCONCLUSIVE_LOW))
    smooth_win = int(bundle.get("smooth_window", SMOOTH_WINDOW))
    min_consec = int(bundle.get("min_consecutive", MIN_CONSECUTIVE_WINDOWS))

    smoother = TemporalSmoother(
        window_size=smooth_win,
        threshold=threshold,
        inconclusive_low=low_thr,
        min_consecutive=min_consec,
    )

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

            print(
                f"[simulate-live] Streaming {len(raw_clip)} raw {clip_fs:.0f} Hz EEG windows "
                f"from {test_npz.name} ({rec_ids[0]}, thr={threshold:.2f}, min_consec={min_consec})"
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
                    smoother.reset()
                prev_rec = cur_rec
                prev_ts = cur_ts

                result = predict_window(
                    raw_clip[step],
                    fs=clip_fs,
                    notch_freq=notch_freq,
                    model_bundle=bundle,
                    preprocessed=False,
                )
                smoothed = smoother.update(result["probability"])
                truth = "Seizure" if y_clip[step] == 1 else "Normal"
                print(
                    f"  Win {step + 1:02d} | {cur_rec} @ {cur_ts:6.1f}s | "
                    f"Truth: {truth:<7} | "
                    f"Raw P={smoothed['raw_probability']:.4f} | "
                    f"Smooth P={smoothed['smoothed_probability']:.4f} | "
                    f"State: {smoothed['state']}"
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
        result = predict_window(
            raw_window,
            fs=NATIVE_FS,
            notch_freq=notch_freq,
            model_bundle=bundle,
            preprocessed=False,
        )
        smoothed = smoother.update(result["probability"])
        truth = "Seizure" if is_seizure else "Normal"
        print(
            f"  Win {step:02d} | Truth: {truth:<7} | "
            f"Raw P={smoothed['raw_probability']:.4f} | "
            f"Smooth P={smoothed['smoothed_probability']:.4f} | "
            f"State: {smoothed['state']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not any(
        [
            args.generate_sample,
            args.preprocess,
            args.train,
            args.evaluate,
            args.loso,
            args.simulate_live,
        ]
    ):
        parser.print_help()
        return 0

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
            notch_freq=args.notch_freq,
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
        _run_evaluate()

    if args.loso:
        _run_loso()

    if args.simulate_live:
        _run_simulate_live(use_synthetic=args.synthetic, notch_freq=args.notch_freq)

    return 0


if __name__ == "__main__":
    sys.exit(main())
