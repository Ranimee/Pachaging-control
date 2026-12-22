"""Extend Ultralytics validation with fixed-threshold detection scores."""

from copy import copy

import numpy as np
from ultralytics.models.yolo.obb import OBBTrainer, OBBValidator

from config import CONFIDENCE_THRESHOLD, MATCH_IOU, POCKET_RECORDINGS, VALIDATION_WORKERS
from data_loader import build_training_validation_loader


def detection_scores(tp, fp, fn):
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "jaccard": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
    }


def iou_column(thresholds, threshold):
    columns = np.flatnonzero(np.isclose(thresholds, threshold))
    if len(columns) != 1:
        available = ", ".join(f"{value:.2f}" for value in thresholds)
        raise ValueError(f"ProbIoU {threshold:g} must match one validator column. Available: {available}")
    return int(columns[0])


class DetectionValidator(OBBValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.targets = np.zeros(self.nc, dtype=int)
        self.predictions = np.zeros(self.nc, dtype=int)
        self.correct = np.zeros(self.nc, dtype=int)
        self.match_column = iou_column(self.iouv.tolist(), MATCH_IOU)

    def _process_batch(self, predictions, targets):
        # Keep Ultralytics mAP matching over its full confidence range.
        result = super()._process_batch(predictions, targets)
        classes = targets["cls"].int().cpu().numpy().reshape(-1)
        self.targets += np.bincount(classes, minlength=self.nc)

        # Match at the fixed confidence threshold for precision, recall and Jaccard.
        keep = predictions["conf"] >= CONFIDENCE_THRESHOLD
        if keep.any():
            selected = {key: predictions[key][keep] for key in ("conf", "cls", "bboxes")}
            matches = super()._process_batch(selected, targets)["tp"][:, self.match_column]
            predicted_classes = selected["cls"].int().cpu().numpy().reshape(-1)
            self.predictions += np.bincount(predicted_classes, minlength=self.nc)
            self.correct += np.bincount(predicted_classes[matches], minlength=self.nc)
        return result

    def threshold_scores(self):
        false_positives = self.predictions - self.correct
        false_negatives = self.targets - self.correct
        overall = detection_scores(int(self.correct.sum()), int(false_positives.sum()), int(false_negatives.sum()))
        per_class = {
            name: detection_scores(int(self.correct[i]), int(false_positives[i]), int(false_negatives[i]))
            for i, name in self.names.items()
        }
        return overall, per_class

    def get_stats(self):
        native = super().get_stats()
        overall, per_class = self.threshold_scores()
        native.update({f"detection/{key}": overall[key] for key in ("precision", "recall", "jaccard")})
        if POCKET_RECORDINGS:
            for name in ("pocket_empty", "pocket_with_label"):
                for key in ("precision", "recall", "jaccard"):
                    native[f"detection/{name}/{key}"] = per_class[name][key]
        return native


class DetectionTrainer(OBBTrainer):
    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val" and VALIDATION_WORKERS is not None:
            return build_training_validation_loader(self, dataset_path, batch_size, rank, VALIDATION_WORKERS)
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def get_validator(self):
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def label_loss_items(items, prefix="train"):
    return {f"{prefix}/{name}": round(float(value), 5) for name, value in items.items()}


def loss_values(metrics, prefix):
    components = {
        key.removeprefix(prefix): float(value)
        for key, value in metrics.items()
        if key.startswith(prefix)
    }
    if not components:
        raise RuntimeError(f"No loss components returned for {prefix}.")
    return {"total": sum(components.values()), **components}


def mean_average_precision(metrics):
    return {
        "mAP50": float(metrics["metrics/mAP50(B)"]),
        "mAP50-95": float(metrics["metrics/mAP50-95(B)"]),
    }
