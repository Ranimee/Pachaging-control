"""Fine-tune YOLO on the training split and monitor the validation split."""

import json
import os

import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

import config
from data_loader import dataset_config, prepare_dataset, training_dataset_config
from metrics import DetectionTrainer
from reporting import PocketCheckpoint, TrainingLogger, plot_history, save_checkpoint


def training_options(data):
    return {
        "data": str(data), "device": config.DEVICE, "epochs": config.EPOCHS, "imgsz": config.IMAGE_SIZE,
        "batch": config.BATCH_SIZE, "workers": config.WORKERS, "seed": config.SEED, "amp": config.AMP,
        "project": str(config.RUN_DIR.parent), "name": config.RUN_NAME, "exist_ok": True, "save": True,
        "plots": False, "optimizer": config.OPTIMIZER, "lr0": config.LR0, "lrf": config.LRF,
        "cos_lr": config.COS_LR, "patience": config.PATIENCE, "weight_decay": config.WEIGHT_DECAY,
        "warmup_epochs": config.WARMUP_EPOCHS, "momentum": config.MOMENTUM, "warmup_bias_lr": config.WARMUP_BIAS_LR,
        "close_mosaic": config.CLOSE_MOSAIC, "fliplr": config.FLIPLR, "scale": config.SCALE, "mosaic": config.MOSAIC,
        "degrees": config.DEGREES, "perspective": config.PERSPECTIVE, "hsv_h": config.HSV_H,
    }


def main():
    config.validate_run_name(config.RUN_NAME)
    if config.DEVICE != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    if config.RUN_DIR.exists():
        raise FileExistsError(f"{config.RUN_DIR} exists. Change RUN_NAME in config.py for a new experiment.")

    if config.PREPARE_DATASET:
        prepare_dataset()
    source = dataset_config()
    config.RUN_DIR.mkdir(parents=True, exist_ok=False)
    data = training_dataset_config(source, config.RUN_DIR, config.TRAIN_FRAME_STRIDE)
    options = training_options(data)
    snapshot = {
        **options, "model": str(config.MODEL_WEIGHTS), "experiment": config.EXPERIMENT,
        "source_data": str(source), "train_frame_stride": config.TRAIN_FRAME_STRIDE,
        "validation_workers": config.VALIDATION_WORKERS,
        "checkpoint_interval": config.CHECKPOINT_INTERVAL, "log_interval": config.LOG_INTERVAL,
        "save_pocket_best": config.SAVE_POCKET_BEST,
    }
    settings_json = json.dumps(snapshot, indent=2) + "\n"
    (config.RUN_DIR / "config_snapshot.json").write_text(settings_json, encoding="utf-8")
    print(settings_json, end="", flush=True)
    os.chdir(config.ROOT)

    model = YOLO(config.MODEL_WEIGHTS)
    logger = TrainingLogger(config.TENSORBOARD_DIR / "training")
    model.add_callback("on_fit_epoch_end", logger.log_epoch)
    model.add_callback("on_model_save", save_checkpoint)
    if config.SAVE_POCKET_BEST:
        model.add_callback("on_model_save", PocketCheckpoint().save_if_better)

    # Use this project's ten-epoch logging schedule.
    builtin_tensorboard = SETTINGS["tensorboard"]
    dict.__setitem__(SETTINGS, "tensorboard", False)
    try:
        model.train(trainer=DetectionTrainer, **options)
    finally:
        logger.close()
        dict.__setitem__(SETTINGS, "tensorboard", builtin_tensorboard)

    plot_history(config.RUN_DIR / "results.csv", config.PLOTS_DIR)
    print(f"Best weights: {model.trainer.best}")
    print("Run python test.py to evaluate the saved checkpoint on the test split.")


if __name__ == "__main__":
    main()
