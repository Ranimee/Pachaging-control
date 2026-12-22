"""Run native OBB validation and write threshold and error breakdowns."""

import csv
import hashlib
import json
import math
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.obb import OBBValidator
from ultralytics.utils.metrics import ConfusionMatrix, OBBMetrics, batch_probiou
from ultralytics.utils.ops import scale_boxes

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data_loader import dataset_config
from metrics import detection_scores, iou_column, loss_values, mean_average_precision
from reporting import read_history
from tools.crosscheck_metrics import snapshot_checkpoint


@dataclass
class FrameResult:
    path: Path
    section: int
    target_cls: np.ndarray
    targets: np.ndarray
    areas_640: np.ndarray
    pred_cls: np.ndarray
    predictions: np.ndarray
    conf: np.ndarray
    native_tp: np.ndarray
    matched_targets: np.ndarray


def match_target_indices(overlaps, targets, predictions, threshold):
    """Track target indices using the installed validator's greedy ordering."""
    matches = np.full(len(predictions), -1, dtype=int)
    if not len(targets) or not len(predictions):
        return matches
    eligible = np.where(targets[:, None] == predictions, overlaps, -1)
    claimed = np.zeros(len(targets), dtype=bool)
    for index in np.flatnonzero((eligible >= threshold).any(axis=0)):
        candidates = np.where(claimed, -1, eligible[:, index])
        target = int(candidates.argmax())
        if candidates[target] >= threshold:
            matches[index] = target
            claimed[target] = True
    return matches


class EvaluationValidator(OBBValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.frames = []
        self.match_column = iou_column(self.iouv.tolist(), config.MATCH_IOU)

    def _process_batch(self, predictions, targets):
        native = super()._process_batch(predictions, targets)
        target_cls = targets["cls"].int().cpu().numpy().reshape(-1)
        pred_cls = predictions["cls"].int().cpu().numpy().reshape(-1)
        overlaps = batch_probiou(targets["bboxes"], predictions["bboxes"]).cpu().numpy()
        matches = match_target_indices(overlaps, target_cls, pred_cls, config.MATCH_IOU)
        np.testing.assert_array_equal(matches >= 0, native["tp"][:, self.match_column])
        path = Path(targets["im_file"])
        frame = int(path.stem.removeprefix("frame_"))
        shape = targets["ori_shape"]
        original_targets = scale_boxes(
            targets["imgsz"], targets["bboxes"].clone(), shape, ratio_pad=targets["ratio_pad"], xywh=True,
        ).cpu().numpy()
        original_predictions = self.scale_preds(predictions, targets)["bboxes"].cpu().numpy()
        areas = original_targets[:, 2] * original_targets[:, 3] * (640 / max(shape)) ** 2
        self.frames.append(FrameResult(
            path, bisect_right(config.SECTION_ENDS, frame) + 1, target_cls, original_targets, areas,
            pred_cls, original_predictions, predictions["conf"].cpu().numpy(), native["tp"], matches,
        ))
        return native

    def get_stats(self):
        self.metrics.frames = self.frames
        return super().get_stats()


def scores_at_threshold(frames, names, confidence):
    targets = np.zeros(len(names), dtype=int)
    predictions = np.zeros(len(names), dtype=int)
    correct = np.zeros(len(names), dtype=int)
    for frame in frames:
        keep = frame.conf >= confidence
        detected = frame.pred_cls[keep]
        matched = frame.matched_targets[keep] >= 0
        targets += np.bincount(frame.target_cls, minlength=len(names))
        predictions += np.bincount(detected, minlength=len(names))
        correct += np.bincount(detected[matched], minlength=len(names))
    rows = {}
    for i, name in enumerate(names.values()):
        rows[name] = detection_scores(int(correct[i]), int(predictions[i] - correct[i]), int(targets[i] - correct[i]))
    rows["overall"] = detection_scores(int(correct.sum()), int((predictions - correct).sum()), int((targets - correct).sum()))
    for row in rows.values():
        p, r = row["precision"], row["recall"]
        row["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return rows


def confidence_sweep(frames, names):
    rows = []
    for threshold in config.EVALUATION_CONFIDENCES:
        for name, scores in scores_at_threshold(frames, names, threshold).items():
            rows.append({"class": name, "confidence": threshold, **scores})
    optimal = {}
    for name in (*names.values(), "overall"):
        choices = [row for row in rows if row["class"] == name]
        optimal[name] = max(choices, key=lambda row: (row["f1"], row["confidence"]))
    return rows, optimal


def native_ap_rows(metrics, names):
    class_indices = {int(key): i for i, key in enumerate(metrics.box.ap_class_index)}
    rows = []
    for index, name in names.items():
        i = class_indices.get(index)
        row = {"class": name, "targets": int(metrics.nt_per_class[index])}
        for key, values in (("mAP50", metrics.box.ap50), ("mAP50-95", metrics.box.ap)):
            row[key] = float(values[i]) if i is not None else None
        rows.append(row)
    rows.append({"class": "overall", "targets": int(metrics.nt_per_class.sum()), **mean_average_precision(metrics.results_dict)})
    return rows


def section_metrics(frames, names, confidence):
    ap_rows = []
    score_rows = []
    for section in range(1, len(config.SECTION_ENDS) + 2):
        subset = [frame for frame in frames if frame.section == section]
        if not subset:
            continue
        native = OBBMetrics(names)
        # The native AP implementation computes section AP from the exact same matches.
        native.stats = {
            "tp": [frame.native_tp for frame in subset],
            "conf": [frame.conf for frame in subset],
            "pred_cls": [frame.pred_cls for frame in subset],
            "target_cls": [frame.target_cls for frame in subset],
            "target_img": [np.unique(frame.target_cls) for frame in subset],
        }
        native.process()
        ap_rows.extend({"section": section, "images": len(subset), **row} for row in native_ap_rows(native, names))
        score_rows.extend(
            {"section": section, "class": name, **scores}
            for name, scores in scores_at_threshold(subset, names, confidence).items()
        )
    return ap_rows, score_rows


def missed_targets(frame, confidence):
    claimed = np.zeros(len(frame.target_cls), dtype=bool)
    hits = frame.matched_targets[(frame.conf >= confidence) & (frame.matched_targets >= 0)]
    claimed[hits] = True
    return ~claimed


def recall_by_size(frames, names, confidence):
    targets = np.zeros((3, len(names)), dtype=int)
    hits = np.zeros_like(targets)
    for frame in frames:
        groups = np.searchsorted(config.AREA_TERCILES_640, frame.areas_640)
        np.add.at(targets, (groups, frame.target_cls), 1)
        matched = ~missed_targets(frame, confidence)
        np.add.at(hits, (groups[matched], frame.target_cls[matched]), 1)
    rows = []
    for group, size in enumerate(("small", "medium", "large")):
        counts = [(name, int(targets[group, i]), int(hits[group, i])) for i, name in names.items()]
        counts.append(("overall", int(targets[group].sum()), int(hits[group].sum())))
        rows.extend(
            {"size": size, "class": name, "targets": total, "matched": matched,
             "recall": matched / total if total else None}
            for name, total, matched in counts
        )
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_confusion_matrix(directory, frames, names, confidence):
    matrix = ConfusionMatrix(names=names, task="obb")
    for frame in frames:
        # Filter explicitly so the report and confusion matrix have the same confidence boundary.
        keep = frame.conf >= confidence
        predictions = {
            "bboxes": torch.from_numpy(frame.predictions[keep]), "cls": torch.from_numpy(frame.pred_cls[keep]),
            "conf": torch.from_numpy(frame.conf[keep]),
        }
        targets = {"bboxes": torch.from_numpy(frame.targets), "cls": torch.from_numpy(frame.target_cls)}
        matrix.process_batch(predictions, targets, conf=-1, iou_thres=config.MATCH_IOU)
    labels = [*names.values(), "background"]
    write_csv(directory / "confusion_matrix.csv", [
        {"predicted / ground truth": name, **dict(zip(labels, counts.astype(int)))}
        for name, counts in zip(labels, matrix.matrix)
    ])
    matrix.plot(normalize=False, save_dir=directory)


def draw_box(image, box, caption, color):
    x, y, width, height, angle = map(float, box)
    corners = cv2.boxPoints(((x, y), (width, height), math.degrees(angle))).round().astype(np.int32)
    cv2.polylines(image, [corners], True, color, 3, cv2.LINE_AA)
    left, top = corners.min(axis=0)
    position = (max(2, int(left)), max(24, int(top) - 5))
    cv2.putText(image, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def write_qa(directory, frames, names, confidence):
    candidates = []
    for frame in frames:
        misses = np.flatnonzero(missed_targets(frame, confidence))
        false = np.flatnonzero((frame.conf >= confidence) & (frame.matched_targets < 0))
        if len(misses) or len(false):
            candidates.append((len(misses) + len(false), len(misses), float(frame.conf[false].max(initial=0)), frame, misses, false))
    candidates.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3].path.name))
    qa = directory / "qa_images"
    qa.mkdir()
    rows = []
    for rank, (_, _, _, frame, misses, false) in enumerate(candidates[:config.EVALUATION_QA_LIMIT], start=1):
        image = cv2.imread(str(frame.path))
        if image is None:
            raise OSError(f"Cannot read QA source image {frame.path}.")
        for i in misses:
            draw_box(image, frame.targets[i], f"Miss: {names[int(frame.target_cls[i])]}", (60, 70, 255))
        for i in false:
            draw_box(image, frame.predictions[i], f"FP: {names[int(frame.pred_cls[i])]} {frame.conf[i]:.2f}", (0, 220, 255))
        filename = f"{rank:02d}_{frame.path.stem}.jpg"
        if not cv2.imwrite(str(qa / filename), image):
            raise OSError(f"Cannot write {qa / filename}.")
        rows.append({"image": filename, "section": frame.section, "misses": len(misses), "false_positives": len(false)})
    if rows:
        write_csv(qa / "index.csv", rows)
    return len(rows)


def validation_threshold(run, checkpoint, digest):
    path = run / "eval_val" / checkpoint.stem / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Evaluate this checkpoint on val first: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["split"] != "val" or summary["checkpoint_sha256"] != digest:
        raise ValueError("The validation report does not match this exact checkpoint.")
    return float(summary["selected_confidence"])


def evaluation_settings(run):
    path = run / "args.yaml"
    recorded = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {
        "imgsz": recorded.get("imgsz", config.IMAGE_SIZE),
        "batch": recorded.get("batch", config.BATCH_SIZE),
        "device": config.DEVICE,
        "workers": 0,
        "plots": False,
        "conf": 0.01,  # Native OBB validation default in Ultralytics 8.4.217.
    }


def checkpoint_epoch(model, weights, history):
    epoch = int(model.ckpt.get("epoch", -1))
    if epoch >= 0:
        return epoch + 1
    # Ultralytics strips the epoch from finalized best.pt and last.pt.
    if history and weights.name == "best.pt":
        return int(max(history, key=lambda row: (row["metrics/mAP50-95(B)"], row["epoch"]))["epoch"])
    if history and weights.name == "last.pt":
        return int(history[-1]["epoch"])
    return None


def run_native_validation(model, split, directory, settings, data=None):
    data = dataset_config() if data is None else data
    if split == "val":
        metrics = model.val(
            validator=EvaluationValidator, data=str(data), split=split,
            project=str(directory), name="native", exist_ok=True, verbose=False, **settings,
        )
        return metrics, None

    from test import validate_with_loss

    args = {**settings, "data": str(data), "split": split, "task": "obb"}
    validator = EvaluationValidator(save_dir=directory, args=args)
    return validate_with_loss(model, validator, data)


def write_reports(directory, metrics, split, confidence):
    frames, names = metrics.frames, metrics.names
    optimal = None
    threshold_source = "checkpoint validation report"
    if split == "val":
        sweep, optimal = confidence_sweep(frames, names)
        if confidence is None:
            confidence = optimal["overall"]["confidence"]
            threshold_source = "validation micro-F1 sweep"
        else:
            threshold_source = "fixed confidence used for pocket checkpoint selection"
        write_csv(directory / "confidence_sweep.csv", sweep)
        write_csv(directory / "optimal_thresholds.csv", list(optimal.values()))

    scores = scores_at_threshold(frames, names, confidence)
    ap = native_ap_rows(metrics, names)
    section_ap, section_scores = section_metrics(frames, names, confidence)
    size_recall = recall_by_size(frames, names, confidence)
    write_csv(directory / "per_class_ap.csv", ap)
    write_csv(directory / "selected_threshold_scores.csv", [{"class": name, **row} for name, row in scores.items()])
    write_csv(directory / "section_ap.csv", section_ap)
    write_csv(directory / "section_scores.csv", section_scores)
    write_csv(directory / "recall_by_size.csv", size_recall)
    write_confusion_matrix(directory, frames, names, confidence)
    qa_count = write_qa(directory, frames, names, confidence)

    outer_bag = []
    if split == "test" and "outer-bag" in names.values():
        ap_by_section = {row["section"]: row for row in section_ap if row["class"] == "outer-bag"}
        outer_bag = [
            {**ap_by_section[row["section"]], **row}
            for row in section_scores if row["class"] == "outer-bag" and row["section"] in (1, 2)
        ]
        if outer_bag:
            write_csv(directory / "outer_bag_by_section.csv", outer_bag)
    empty = [frame for frame in frames if len(frame.target_cls) == 0]
    return {
        "images": len(frames),
        "native_precision": float(metrics.box.mp),
        "native_recall": float(metrics.box.mr),
        **mean_average_precision(metrics.results_dict),
        "ap": ap,
        "selected_confidence": confidence,
        "threshold_source": threshold_source,
        "optimal_confidence": optimal,
        "fixed_scores": scores,
        "size_cutoffs_640": config.AREA_TERCILES_640,
        "size_recall": size_recall,
        "section_ap": section_ap,
        "section_scores": section_scores,
        "outer_bag_by_section": outer_bag,
        "empty_label_images": len(empty),
        "empty_label_false_positives": sum(int((frame.conf >= confidence).sum()) for frame in empty) if empty else None,
        "empty_label_limitation": None if empty else "False positives in object-free scenes cannot be measured.",
        "confusion_matrix_matching": "Native class-agnostic matching at the selected confidence.",
        "qa_images": qa_count,
    }


def evaluate_checkpoint(weights, split, run, *, data=None, output=None):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test.")
    weights = Path(weights).resolve()
    run = Path(run).resolve()
    output = run / f"eval_{split}" / weights.stem if output is None else Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Evaluation already exists: {output}")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.parent.mkdir(parents=True, exist_ok=True)

    settings = evaluation_settings(run)
    history_path = run / "results.csv"
    history = read_history(history_path) if history_path.is_file() else []
    with TemporaryDirectory(prefix="evaluation-") as temporary, TemporaryDirectory(dir=output.parent) as staging:
        checkpoint = Path(temporary) / weights.name
        snapshot_checkpoint(weights, checkpoint)
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        confidence = None
        if split == "test":
            confidence = validation_threshold(run, weights, digest)
        elif weights.stem == "best_pocket":
            confidence = config.CONFIDENCE_THRESHOLD
        model = YOLO(str(checkpoint))
        directory = Path(staging) / "report"
        directory.mkdir()
        metrics, loss = run_native_validation(model, split, directory, settings, data)
        summary = write_reports(directory, metrics, split, confidence)
        if data is not None and config.POCKET_HOLDOUT_START_FRAME is not None:
            start = config.POCKET_HOLDOUT_START_FRAME
            insertion = [frame for frame in metrics.frames if int(frame.path.stem.removeprefix("frame_")) >= start]
            summary["held_out_insertion"] = {
                "start_frame": start, "images": len(insertion),
                "scores": scores_at_threshold(insertion, metrics.names, config.CONFIDENCE_THRESHOLD),
            }
        summary.update({
            "split": split, "weights": str(weights), "checkpoint_sha256": digest,
            "checkpoint_epoch": checkpoint_epoch(model, weights, history),
            "imgsz": settings["imgsz"], "candidate_floor": settings["conf"], "match_iou": config.MATCH_IOU,
            "loss": loss,
        })
        if history:
            summary["last_epoch_training_loss"] = loss_values(history[-1], "train/")
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        directory.rename(output)
    print(f"{split} {weights.name}: mAP50={summary['mAP50']:.4f}, mAP50–95={summary['mAP50-95']:.4f}, "
          f"confidence={summary['selected_confidence']:.2f} — {output}")
    return summary


def main():
    run = config.RUN_DIR
    checkpoints = config.EVALUATION_CHECKPOINTS if config.EVALUATION_SPLIT == "val" else (config.TEST_WEIGHTS,)
    for name in checkpoints:
        evaluate_checkpoint(run / "weights" / name, config.EVALUATION_SPLIT, run)
    if config.EVALUATION_SPLIT == "val" and config.POCKET_BASE_DATASET:
        holdout = config.DATASET_DIR / "pink_holdout.yaml"
        for label, weights in (("baseline", config.ROOT / config.MODEL_WEIGHTS), ("candidate", config.TEST_WEIGHTS)):
            evaluate_checkpoint(weights, "val", run, data=holdout, output=run / "eval_pink" / label)


if __name__ == "__main__":
    main()
