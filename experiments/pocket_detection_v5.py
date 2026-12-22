"""Five classes: split packaging_material into inner_sleeve and outer_bag, with full hue randomization.

The dataset is built by tools/split_packaging_classes.py from the V2 and V4 datasets, with the same
train, validation and test images. The sleeve/bag split lets the controller check that the sleeved
harness goes into the outer bag before the package can complete. Bags and sleeves come in many
colors, so every training image gets a random hue and the model has to learn shape and purpose.
"""

from experiments.pocket_detection_v3 import DEGREES, PERSPECTIVE, SCALE
from experiments.pocket_detection_v4 import POCKET_RECORDINGS as v4_recordings
from experiments.pocket_detection_v2 import POCKET_RECORDINGS as v2_recordings


RUN_NAME = "pocket_detection_v5"
DATASET_DIR = "data/pocket_detection_v5"
POCKET_RECORDINGS = (*v2_recordings, *v4_recordings)  # Sources of the dataset; enables pocket metrics.
MODEL_WEIGHTS = "runs/pocket_detection_v4/weights/best_pocket.pt"  # The new five-class head is rebuilt.
EPOCHS = 50
VALIDATION_WORKERS = 2
SAVE_POCKET_BEST = True
HSV_H = 0.5
