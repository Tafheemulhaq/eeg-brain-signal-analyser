"""Central configuration for EEG seizure detection and screening pipeline."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CHBMIT_DIR = DATA_DIR / "raw" / "chbmit"
PROCESSED_DIR = DATA_DIR / "processed"
SEIZURE_8CH_PROCESSED_DIR = PROCESSED_DIR / "seizure_8ch"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "seizure_rf.joblib"
SEIZURE_8CH_MODEL_PATH = MODELS_DIR / "seizure_rf_8ch.joblib"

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

# Resting-state Dementia / Alzheimer's (NEMAR on004504 / ds004504) configuration
RAW_ON004504_DIR = DATA_DIR / "raw" / "on004504"
DEMENTIA_PROCESSED_DIR = PROCESSED_DIR / "dementia"
DEMENTIA_8CH_PROCESSED_DIR = PROCESSED_DIR / "dementia_8ch"
DEMENTIA_LIVE_CLIPS_PATH = DEMENTIA_PROCESSED_DIR / "live_clips.npz"
DEMENTIA_8CH_LIVE_CLIPS_PATH = DEMENTIA_8CH_PROCESSED_DIR / "live_clips.npz"
DEMENTIA_MODEL_PATH = MODELS_DIR / "dementia_rf.joblib"
ON004504_BASE_URL = "https://data.nemar.org/on004504/latest"

DEMENTIA_NATIVE_FS = 500  # Hz (AHEPA Hospital EEG recordings)
DEMENTIA_TARGET_FS = 256  # Hz (consistent with pipeline DSP)
DEMENTIA_WINDOW_SEC = 4.0
DEMENTIA_WINDOW_SAMPLES = int(DEMENTIA_TARGET_FS * DEMENTIA_WINDOW_SEC)  # 1024 samples
DEMENTIA_BANDPASS_LOW = 0.5  # Hz
DEMENTIA_BANDPASS_HIGH = 45.0  # Hz
DEMENTIA_NOTCH_FREQ = 50.0  # Hz (European 50 Hz mains for AHEPA Greece)
DEMENTIA_MAX_PTP_UV = 250.0  # Peak-to-peak artifact rejection threshold (uV)
DEMENTIA_MIN_STD_UV = 0.1  # Flatline rejection threshold (uV)

DEMENTIA_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Standard 19 10-20 scalp EEG channels
DEMENTIA_CHANNELS_10_20 = [
    "FP1",
    "FP2",
    "F7",
    "F3",
    "FZ",
    "F4",
    "F8",
    "T3",
    "C3",
    "CZ",
    "C4",
    "T4",
    "T5",
    "P3",
    "PZ",
    "P4",
    "T6",
    "O1",
    "O2",
]

DEMENTIA_REGIONS = {
    "frontal": ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"),
    "temporal": ("T3", "T4", "T5", "T6"),
    "central": ("C3", "C4", "CZ"),
    "posterior": ("P3", "P4", "PZ", "O1", "O2"),
}

DEMENTIA_ASYMMETRY_PAIRS = (
    ("FP1", "FP2"),
    ("F3", "F4"),
    ("F7", "F8"),
    ("T3", "T4"),
    ("T5", "T6"),
    ("C3", "C4"),
    ("P3", "P4"),
    ("O1", "O2"),
)

# Shared 8-channel 10-20 headset montage (referenced to A1/A2)
HEADSET_8CH_ELECTRODES = ["F3", "F4", "C3", "C4", "T3", "T4", "O1", "O2"]
SEIZURE_8CH_BIPOLAR_CHANNELS = [
    "F3-C3",
    "F4-C4",
    "C3-O1",
    "C4-O2",
    "T7-O1",
    "T8-O2",
    "F3-T7",
    "F4-T8",
]

DEMENTIA_BINARY_GROUPS = {"C": 0, "A": 1}
DEMENTIA_MULTICLASS_GROUPS = {"C": 0, "A": 1, "F": 2}
DEMENTIA_INCONCLUSIVE_LOW = 0.40
DEMENTIA_INCONCLUSIVE_HIGH = 0.60
DEMENTIA_MULTICLASS_MIN_CONFIDENCE = 0.45
DEMENTIA_CV_FOLDS = 5
DEMENTIA_TEST_SIZE = 0.20
DEMENTIA_LOGREG_C_GRID = (0.005, 0.01, 0.05, 0.1, 0.5, 1.0)
