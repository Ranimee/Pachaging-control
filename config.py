"""Edit these settings before running train.py or test.py."""

import os
import re
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET_ARCHIVE = ROOT / "data" / "raw" / "dataset.zip"
DATASET_DIR = ROOT / "data" / "processed"
POCKET_RECORDINGS = ()
POCKET_BASE_DATASET = None
POCKET_HOLDOUT_START_FRAME = None
COMPARISON_RUN = None
SAVE_POCKET_BEST = False

# Hold out chronological blocks within each section of the Take 3 video.
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10
SECTION_ENDS = (12186, 19771)
PREPARE_DATASET = False

# Training settings. Choose a new run name for a new experiment.
DEVICE = 0
MODEL_WEIGHTS = "yolo26n-obb.pt"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8
WORKERS = 4
VALIDATION_WORKERS = None  # None uses Ultralytics' default.
SEED = 0
AMP = True
OPTIMIZER = "AdamW"
LR0 = 0.001429
LRF = 0.01
COS_LR = False
PATIENCE = 100
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0
# Baseline optimizer=auto resolved to these AdamW and bias warmup settings.
MOMENTUM = 0.9
WARMUP_BIAS_LR = 0.0
CLOSE_MOSAIC = 10
FLIPLR = 0.5
SCALE = 0.5
DEGREES = 0.0
PERSPECTIVE = 0.0
MOSAIC = 1.0
HSV_H = 0.015  # Hue shift fraction. 0.5 lets bags and sleeves take any color during training.
TRAIN_FRAME_STRIDE = 1

# Training and testing share a run folder.
RUNS_DIR = ROOT / "runs"
RUN_NAME = "experiment_01"
ACTIVE_EXPERIMENT = "pocket_detection_v3"  # Set to None to use the baseline settings above.


def validate_run_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"Invalid run name {name!r}. Use letters, digits, underscores or hyphens.")


def experiment_overrides(name):
    validate_run_name(name)
    values = runpy.run_path(str(ROOT / "experiments" / f"{name}.py"))
    overrides = {key: value for key, value in values.items() if key.isupper()}
    allowed = {
        "RUN_NAME", "MODEL_WEIGHTS", "DEVICE", "EPOCHS", "IMAGE_SIZE", "BATCH_SIZE", "WORKERS", "VALIDATION_WORKERS",
        "SEED", "AMP",
        "OPTIMIZER", "LR0", "LRF", "COS_LR", "PATIENCE", "WEIGHT_DECAY", "WARMUP_EPOCHS", "MOMENTUM",
        "WARMUP_BIAS_LR", "CLOSE_MOSAIC", "FLIPLR", "SCALE", "MOSAIC", "TRAIN_FRAME_STRIDE",
        "DATASET_DIR", "POCKET_RECORDINGS", "POCKET_BASE_DATASET", "COMPARISON_RUN", "SAVE_POCKET_BEST",
        "DEGREES", "PERSPECTIVE", "POCKET_HOLDOUT_START_FRAME", "HSV_H", "RUNS_DIR",
    }
    unknown = overrides.keys() - allowed
    if unknown or "RUN_NAME" not in overrides:
        raise ValueError(f"Override {name!r} requires RUN_NAME and uses unsupported keys: {sorted(unknown)}")
    validate_run_name(overrides["RUN_NAME"])
    return overrides


EXPERIMENT = os.environ.get("EXPERIMENT", ACTIVE_EXPERIMENT)
if EXPERIMENT:
    globals().update(experiment_overrides(EXPERIMENT))

DATASET_DIR = ROOT / DATASET_DIR
DATA_YAML = DATASET_DIR / "data.yaml"
RUN_DIR = Path(RUNS_DIR) / RUN_NAME
PLOTS_DIR = RUN_DIR / "plots"
TENSORBOARD_DIR = RUN_DIR / "tensorboard"
TEST_WEIGHTS = RUN_DIR / "weights" / ("best_pocket.pt" if SAVE_POCKET_BEST else "best.pt")
TEST_VIDEO = None  # Set to the path of an unlabeled video for visual testing.
LIVE_SOURCE = None  # Set to 0 for the first camera, or to a camera stream URL.
LIVE_WEIGHTS = ROOT / "runs" / "pocket_detection_v4" / "weights" / "best_pocket.pt"
SHADOW_EVENTS = None  # Set to ROOT / "tests" / "fixtures" / "three_scan_events.csv" to run the offline replay.
SHADOW_SCORES = (ROOT / "runs" / "pocket_detection_v4" / "eval_video"
                 / "WIN_20261029_12_15_46_Pro" / "predictions.csv")
CHECKPOINT_INTERVAL = 50
LOG_INTERVAL = 10

# Detection metrics require a correct class and an overlapping oriented box.
CONFIDENCE_THRESHOLD = 0.25
MATCH_IOU = 0.50

# Evaluation settings. Choose test only for an approved final candidate.
EVALUATION_SPLIT = "val"
EVALUATION_CHECKPOINTS = ("best.pt", "last.pt")
if SAVE_POCKET_BEST:
    EVALUATION_CHECKPOINTS += ("best_pocket.pt",)
EVALUATION_CONFIDENCES = tuple(step / 20 for step in range(1, 13))
AREA_TERCILES_640 = (18724.2, 49140.7)
EVALUATION_QA_LIMIT = 20
