"""Central configuration for EEG seizure detection and screening pipeline."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CHBMIT_DIR = DATA_DIR / "raw" / "chbmit"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "seizure_rf.joblib"

# Signal acquisition & resampling parameters
NATIVE_FS = 256  # Hz (CHB-MIT native sampling rate)
TARGET_FS = 250  # Hz (unified internal processing rate)
WINDOW_SEC = 2.0
WINDOW_SAMPLES = int(TARGET_FS * WINDOW_SEC)  # 500 samples after resampling
NATIVE_WINDOW_SAMPLES = int(NATIVE_FS * WINDOW_SEC)  # 512 samples at 256 Hz

# Windowing & buffer parameters
TRAIN_OVERLAP = 0.5  # 50% overlap for training windows
EVAL_OVERLAP = 0.0  # non-overlapping windows for held-out evaluation
TRAIN_NON_SEIZURE_RATIO = 4  # 1:4 seizure-to-non-seizure training ratio
SEIZURE_BUFFER_SEC = 300  # 5-minute pre/post-seizure exclusion buffer
BASELINE_WINDOW_COUNT = 150  # 150 x 2s = 5-minute causal baseline median window

# Filtering parameters
BANDPASS_LOW = 0.5  # Hz
BANDPASS_HIGH = 50.0  # Hz
NOTCH_FREQ = 60.0  # Hz (60 Hz for CHB-MIT US mains; set to 50.0 for 50 Hz hardware)
FILTER_ORDER = 4
NOTCH_Q = 30.0

# Spectral band definitions (Hz)
EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 50.0),
}

# Canonical 18-channel bipolar EEG montage common across CHB-MIT subjects
COMMON_BIPOLAR_CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
]

# Subject splits (strictly subject-independent holdout)
TRAIN_SUBJECTS = ["chb01", "chb02", "chb03", "chb05"]
TEST_SUBJECTS = ["chb08"]
ALL_SUBJECTS = TRAIN_SUBJECTS + TEST_SUBJECTS

# Inference, temporal smoothing & screening panel thresholds
INCONCLUSIVE_LOW = 0.40
RECOMMENDED_THRESHOLD = 0.65
RECOMMENDED_THRESHOLD_CAP = 0.75
INCONCLUSIVE_HIGH = RECOMMENDED_THRESHOLD
SMOOTH_WINDOW = 5
MIN_CONSECUTIVE_WINDOWS = 4
ALARM_REFRACTORY_SEC = 30.0
THRESHOLD_SWEEP = (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95)
SEIZURE_DETECTION_TAIL_SEC = 8.0
RANDOM_STATE = 42

# PhysioNet CHB-MIT download metadata
CHBMIT_BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
