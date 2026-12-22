"""Round 1 A: Small model with the cosine schedule."""

RUN_NAME = "experiment_a"
MODEL_WEIGHTS = "yolo26s-obb.pt"
IMAGE_SIZE = 640
BATCH_SIZE = 16
OPTIMIZER = "AdamW"
LR0 = 0.001
COS_LR = True
PATIENCE = 15
EPOCHS = 60
WORKERS = 4
VALIDATION_WORKERS = 2
