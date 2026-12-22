"""Measure the effect of wider zoom and viewpoint augmentation on pocket detection."""

from experiments.pocket_detection_v2 import POCKET_RECORDINGS


RUN_NAME = "pocket_detection_v3"
DATASET_DIR = "data/pocket_detection_v2"
COMPARISON_RUN = "pocket_detection_v2"
MODEL_WEIGHTS = "yolo26n-obb.pt"
EPOCHS = 50
VALIDATION_WORKERS = 2
SAVE_POCKET_BEST = True

# Favor zoom-out because the production pocket occupies fewer pixels.
SCALE = (0.40, 1.35)
DEGREES = 12.0
PERSPECTIVE = 0.0002
