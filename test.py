"""Evaluate a labeled test split or review predictions from recorded and live video."""

import csv
import hashlib
import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.files import increment_path
from ultralytics.utils.torch_utils import select_device

import config
from data_loader import build_test_loader
from metrics import label_loss_items, loss_values
from reporting import log_test_results, read_history


def validate_with_loss(detector, validator, data_path):
    device = select_device(config.DEVICE)
    model = detector.model.to(device).float().eval()
    model.args = get_cfg(overrides=model.args)
    model.criterion = model.init_criterion()
    loss_branch = getattr(model.criterion, "one2one", model.criterion)
    loss_items = {name: torch.zeros((), device=device) for name in loss_branch.loss_names}

    loader = build_test_loader(validator, model, device, data_path)
    validator.dataloader = loader

    # Using the native training-validation path computes loss without updating weights.
    context = SimpleNamespace(
        ema=SimpleNamespace(ema=model),
        device=device,
        data=validator.data,
        amp=False,
        loss_items=loss_items,
        stopper=SimpleNamespace(possible_stop=True),
        epoch=0,
        epochs=1,
        world_size=1,
        label_loss_items=label_loss_items,
    )
    try:
        metrics = validator(trainer=context)
    finally:
        loader.close()

    return validator.metrics, loss_values(metrics, "val/")


def load_review_model(weights, run):
    from tools.evaluate import validation_threshold

    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    confidence = validation_threshold(run, weights, digest)
    return YOLO(str(weights)), confidence


def review_live(source):
    """Show detections as the camera streams frames."""
    weights = Path(config.LIVE_WEIGHTS).expanduser().resolve(strict=True)
    model, confidence = load_review_model(weights, weights.parent.parent)
    title = f"Live packaging review - {weights.parent.parent.name}"
    results = model.predict(source=source, stream=True, stream_buffer=False, device=config.DEVICE,
                            imgsz=config.IMAGE_SIZE, conf=confidence, verbose=False, save=False)
    print(f"Live review at {confidence:.2f} confidence. Press Q or Esc to stop.", flush=True)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)
    try:
        with closing(results):
            for result in results:
                cv2.imshow(title, result.plot())
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


def review_video(video_path):
    """Save an annotated video and one row of per-class confidence scores per frame."""
    video = Path(video_path).expanduser().resolve(strict=True)
    if not video.is_file():
        raise ValueError(f"Choose one video file: {video}")
    model, confidence = load_review_model(config.TEST_WEIGHTS, config.RUN_DIR)
    names = model.names

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video frame rate: {video}")
    finally:
        capture.release()

    root = config.RUN_DIR / "eval_video"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "review"
        staged.mkdir()
        writer = None
        try:
            with (staged / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["frame", *names.values()])
                results = model.predict(str(video), stream=True, device=config.DEVICE, imgsz=config.IMAGE_SIZE,
                                        conf=confidence, verbose=False)
                for frame, result in enumerate(results):
                    image = result.plot()
                    if writer is None:
                        height, width = image.shape[:2]
                        writer = cv2.VideoWriter(str(staged / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (width, height))
                        if not writer.isOpened():
                            raise OSError("Cannot create the annotated MP4.")
                    writer.write(image)
                    scores = dict.fromkeys(names, 0.0)
                    for cls, score in zip(result.obb.cls.int().tolist(), result.obb.conf.tolist()):
                        scores[cls] = max(scores[cls], score)
                    rows.writerow([frame, *(round(score, 5) for score in scores.values())])
        finally:
            if writer is not None:
                writer.release()
        if writer is None:
            raise ValueError(f"No frames were decoded: {video}")
        output = increment_path(root / video.stem)
        staged.rename(output)

    print(f"Reviewed {frame + 1} frames at {confidence:.2f} confidence. Results saved to {output}.")
    return output


def main():
    if config.SHADOW_EVENTS is not None:
        from sequence_controller import replay

        replay(config.SHADOW_EVENTS, config.SHADOW_SCORES, config.ROOT / "runs" / "shadow_replay" / "decisions.csv")
        return

    if config.LIVE_SOURCE is not None:
        review_live(config.LIVE_SOURCE)
        return

    if config.TEST_VIDEO is not None:
        review_video(config.TEST_VIDEO)
        return

    from tools.evaluate import evaluate_checkpoint

    summary = evaluate_checkpoint(config.TEST_WEIGHTS, "test", config.RUN_DIR)
    history_file = config.RUN_DIR / "results.csv"
    history = read_history(history_file) if history_file.is_file() else []
    epoch = int(history[-1]["epoch"]) if history else 0
    scores = summary["fixed_scores"]
    report = {
        "loss": summary["loss"],
        "scores": {**scores["overall"], "mAP50": summary["mAP50"], "mAP50-95": summary["mAP50-95"]},
        "classes": {name: row for name, row in scores.items() if name != "overall"},
    }
    log_test_results(config.TENSORBOARD_DIR / "test", report, epoch)


if __name__ == "__main__":
    main()
