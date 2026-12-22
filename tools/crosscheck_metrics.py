"""Compare native and project P/R using the same validation predictions."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import smooth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from metrics import DetectionValidator, detection_scores


class CrosscheckValidator(DetectionValidator):
    def get_stats(self):
        self.metrics.prediction_stats = {
            key: np.concatenate(self.metrics.stats[key])
            for key in ("tp", "conf", "pred_cls", "target_cls")
        }
        self.metrics.fixed_scores = self.threshold_scores()
        return super().get_stats()


def snapshot_checkpoint(source, destination):
    """Avoid reading a checkpoint while the trainer is rewriting it."""
    for _ in range(5):
        before = source.stat()
        shutil.copy2(source, destination)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            if destination.stat().st_size == after.st_size:
                return
        sleep(0.25)
    raise OSError(f"Could not take a stable snapshot of {source}")


def measured_scores(stats, names, threshold, column):
    keep = stats["conf"] >= threshold
    predictions = stats["pred_cls"][keep].astype(int)
    matched = stats["tp"][keep, column]
    targets = stats["target_cls"].astype(int)
    per_class = {}
    for index, name in names.items():
        tp = int((matched & (predictions == index)).sum())
        per_class[name] = detection_scores(
            tp, int((predictions == index).sum()) - tp, int((targets == index).sum()) - tp,
        )
    micro = detection_scores(*[
        sum(row[key] for row in per_class.values())
        for key in ("true_positives", "false_positives", "false_negatives")
    ])
    macro = {key: float(np.mean([row[key] for row in per_class.values()])) for key in ("precision", "recall")}
    return {"micro": micro, "macro": macro, "classes": per_class}


def validate(weights, floor, work_dir):
    model = YOLO(str(weights))
    metrics = model.val(
        validator=CrosscheckValidator, data=str(config.DATA_YAML), split="val",
        conf=floor, imgsz=config.IMAGE_SIZE, batch=config.BATCH_SIZE,
        device=config.DEVICE, workers=0, plots=False, verbose=False,
        project=str(work_dir), name="validation", exist_ok=True,
    )
    names = metrics.names
    column = 0  # The first native AP column is ProbIoU 0.50.
    box = metrics.box
    best_index = int(smooth(box.f1_curve.mean(0), 0.1).argmax())
    best_threshold = float(box.px[best_index])
    native = measured_scores(metrics.prediction_stats, names, best_threshold, column)
    native["threshold"] = best_threshold
    native["reported_macro"] = {"precision": float(box.mp), "recall": float(box.mr)}
    for i, class_id in enumerate(box.ap_class_index):
        native["classes"][names[int(class_id)]]["reported_precision"] = float(box.p[i])
        native["classes"][names[int(class_id)]]["reported_recall"] = float(box.r[i])
    fixed = measured_scores(metrics.prediction_stats, names, config.CONFIDENCE_THRESHOLD, column)
    custom_micro, custom_classes = metrics.fixed_scores
    return {
        "checkpoint_epoch": int(model.ckpt.get("epoch", -1)) + 1 or None,
        "candidate_floor": floor,
        "fixed_threshold": config.CONFIDENCE_THRESHOLD,
        "native": native,
        "fixed": fixed,
        "custom": {"micro": custom_micro, "classes": custom_classes},
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "gap": {
            key: {
                "averaging": fixed["macro"][key] - fixed["micro"][key],
                "confidence": native["macro"][key] - fixed["macro"][key],
                "interpolation": native["reported_macro"][key] - native["macro"][key],
                "unexplained": fixed["micro"][key] - custom_micro[key],
            }
            for key in ("precision", "recall")
        },
    }


def print_table(report):
    print(f'{"Weights":<8} {"Floor":>5} {"Method":<17} {"Class":<15} {"P":>7} {"R":>7} {"TP":>5} {"FP":>5} {"FN":>5}')
    for weights, passes in report.items():
        for result in passes:
            floor = result["candidate_floor"]
            methods = (
                ("Native shared F1", result["native"]),
                ("Native fixed", result["fixed"]),
                ("Custom fixed", result["custom"]),
            )
            for method, summary in methods:
                for name, values in {"all (micro)": summary["micro"], **summary["classes"]}.items():
                    precision = values.get("reported_precision", values["precision"])
                    recall = values.get("reported_recall", values["recall"])
                    print(f'{weights:<8} {floor:5g} {method:<17} {name:<15} {precision:7.4f} {recall:7.4f} '
                          f'{values["true_positives"]:5} {values["false_positives"]:5} {values["false_negatives"]:5}')
                macro = summary.get("reported_macro", summary.get("macro"))
                if macro:
                    print(f'{weights:<8} {floor:5g} {method:<17} {"all (macro)":<15} '
                          f'{macro["precision"]:7.4f} {macro["recall"]:7.4f}')


def main():
    run = config.ROOT / "runs" / "experiment_01"
    report = {}
    with TemporaryDirectory(prefix="metrics-crosscheck-") as temporary:
        work_dir = Path(temporary)
        for filename in ("best.pt", "last.pt"):
            snapshot_checkpoint(run / "weights" / filename, work_dir / filename)
        for filename in ("best.pt", "last.pt"):
            report[filename] = [validate(work_dir / filename, floor, work_dir) for floor in (0.001, 0.25)]

    print_table(report)
    print("Native per-class shared-F1 P/R is interpolated. Counts are exact at that shared threshold.")
    for filename, passes in report.items():
        for result in passes:
            print(filename, result["candidate_floor"], "native confidence", result["native"]["threshold"], result["gap"])
    (run / "metrics_crosscheck.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
