"""Continue V3 on a short pink-bag trial with the second reinsertion held out."""

from experiments.pocket_detection import exports
from experiments.pocket_detection_v3 import DEGREES, PERSPECTIVE, SCALE, VALIDATION_WORKERS


RUN_NAME = "pocket_detection_v4"
DATASET_DIR = "data/pocket_detection_v4"
POCKET_BASE_DATASET = "data/pocket_detection_v2"
COMPARISON_RUN = "pocket_detection_v3"
MODEL_WEIGHTS = "runs/pocket_detection_v3/weights/best_pocket.pt"
SAVE_POCKET_BEST = True
POCKET_HOLDOUT_START_FRAME = 924

EPOCHS = 6
LR0 = 0.0002
WARMUP_EPOCHS = 1.0
CLOSE_MOSAIC = 2

# The input contains no exported frames between 750 and 826.
# Use the second reinsertion for a separate check after checkpoint selection.
POCKET_RECORDINGS = (
    {
        "archive": exports / "ranim_detection_image-baglabel3.zip",
        "name": "recording_04",
        "val": ((827, 1151),),
        "test": (),
    },
)
