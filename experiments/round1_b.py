"""Round 1 B: Nano model with the same cosine schedule."""

RUN_NAME = "experiment_b"
MODEL_WEIGHTS = "yolo26n-obb.pt"
IMAGE_SIZE = 640
BATCH_SIZE = 8
OPTIMIZER = "AdamW"
LR0 = 0.001
COS_LR = True
PATIENCE = 15
EPOCHS = 60
WORKERS = 4
VALIDATION_WORKERS = 2
