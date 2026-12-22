"""Repeat the Take 4 run with an additional blue-bag recording."""

from experiments.pocket_detection import POCKET_RECORDINGS as base_recordings, exports


RUN_NAME = "pocket_detection_v2"
DATASET_DIR = "data/pocket_detection_v2"
COMPARISON_RUN = "pocket_detection"
MODEL_WEIGHTS = "yolo26n-obb.pt"
EPOCHS = 50
VALIDATION_WORKERS = 2

# The portrait clip shows one removal and reinsertion. Keep it together in training.
POCKET_RECORDINGS = (
    *base_recordings,
    {
        "archive": exports / "ranim_detection_images baglabel2.zip",
        "name": "recording_03",
        "val": (),
        "test": (),
        "uncertain_label_frames": ((380, 426), (656, 685)),
        "uncertain_empty_frames": ((600, 631),),
    },
)
