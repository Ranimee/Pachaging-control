"""One YOLO OBB model for packaging material and pocket states."""

from pathlib import Path


RUN_NAME = "pocket_detection"
DATASET_DIR = "data/pocket_detection"
MODEL_WEIGHTS = "yolo26n-obb.pt"
EPOCHS = 50
VALIDATION_WORKERS = 2

# CVAT exports (zip files). See data/README.md.
exports = Path(__file__).resolve().parents[1] / "data" / "exports"

# Keep the entire blue-bag insertion sequence in validation. The other
# recording supplies training positives. Frame numbers are local to each export.
POCKET_RECORDINGS = (
    {
        "archive": exports / "ranim_detection_images take4 .zip",
        "name": "recording_01",
        "val": ((6079, 6675), (12184, 12779), (20333, 20520)),
        "test": ((8415, 8990), (15333, 15610), (21083, 21270)),
        "uncertain_label_frames": ((12655, 12695), (12729, 12732)),
    },
    {
        "archive": exports / "ranim_detection_images take4 baglabel.zip",
        "name": "recording_02",
        "val": (),
        "test": (),
        "uncertain_label_frames": ((225, 248), (455, 489)),
    },
)
