"""Save training curves, TensorBoard scalars, and periodic weights."""

import csv
from shutil import copy2
from time import sleep

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.tensorboard import SummaryWriter

import config
from config import CHECKPOINT_INTERVAL, LOG_INTERVAL
from metrics import loss_values, mean_average_precision


def log_scalars(writer, group, values, epoch):
    for name, value in values.items():
        writer.add_scalar(f"{group}/{name}", value, epoch)


def validation_scores(metrics):
    # Baseline CSV rows keep their original header.
    jaccard_key = "detection/jaccard" if "detection/jaccard" in metrics else "detection/accuracy"
    return {
        "native/precision": float(metrics["metrics/precision(B)"]),
        "native/recall": float(metrics["metrics/recall(B)"]),
        "custom/precision": float(metrics["detection/precision"]),
        "custom/recall": float(metrics["detection/recall"]),
        "custom/jaccard": float(metrics[jaccard_key]),
        **mean_average_precision(metrics),
        **{key.removeprefix("detection/"): float(value) for key, value in metrics.items()
           if key.startswith("detection/pocket_")},
    }


def log_training_metrics(writer, training, validation, epoch):
    log_scalars(writer, "training/loss", loss_values(training, "train/"), epoch)
    log_scalars(writer, "validation/loss", loss_values(validation, "val/"), epoch)
    log_scalars(writer, "validation", validation_scores(validation), epoch)


class TrainingLogger:
    def __init__(self, directory):
        self.writer = SummaryWriter(log_dir=str(directory))

    def log_epoch(self, trainer):
        epoch = trainer.epoch + 1
        validation = trainer.metrics
        # Ignore Ultralytics' extra callback for the final standalone validation.
        if epoch % LOG_INTERVAL or not any(key.startswith("val/") for key in validation):
            return

        training = trainer.label_loss_items(trainer.tloss)
        log_training_metrics(self.writer, training, validation, epoch)
        self.writer.flush()

    def close(self):
        self.writer.close()


def copy_checkpoint(source, target):
    temporary = target.with_suffix(".tmp")
    copy2(source, temporary)
    temporary.replace(target)


def save_checkpoint(trainer):
    # The trainer reports zero-based epochs. The file name uses the completed epoch.
    epoch = trainer.epoch + 1
    if epoch % CHECKPOINT_INTERVAL:
        return
    directory = trainer.wdir / "checkpoints"
    directory.mkdir(exist_ok=True)
    target = directory / f"epoch_{epoch:04d}.pt"
    copy_checkpoint(trainer.last, target)
    print(f"Checkpoint saved to {target}")


def pocket_f1(metrics, name):
    precision = metrics[f"detection/{name}/precision"]
    recall = metrics[f"detection/{name}/recall"]
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class PocketCheckpoint:
    """Keep the epoch with the highest seated-label F1 at the fixed validation confidence."""

    def __init__(self):
        self.best = (-1.0, -1.0)

    def save_if_better(self, trainer):
        metrics = trainer.metrics
        score = (pocket_f1(metrics, "pocket_with_label"), pocket_f1(metrics, "pocket_empty"))
        if score <= self.best:
            return
        copy_checkpoint(trainer.last, trainer.wdir / "best_pocket.pt")
        self.best = score
        print(f"Pocket checkpoint at epoch {trainer.epoch + 1}: seated-label F1={score[0]:.4f}")


def read_history(path):
    text = path.read_text(encoding="utf-8")
    # Training may be writing the last row while the monitor reads the CSV.
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    return [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(text.splitlines())]


def monitor_completed_epochs(history_path, directory, final_plot, total_epochs):
    """Publish new CSV rows to the live preview without touching training logs."""
    from fcntl import LOCK_EX, LOCK_NB, flock
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    if not history_path.is_file():
        raise FileNotFoundError(f"{history_path} is missing. Start the monitor after the first epoch.")

    source_inode = history_path.stat().st_ino
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "monitor.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            print(f"A completed-epoch monitor is already running for {directory}.")
            return

        events = EventAccumulator(str(directory)).Reload()
        tag = "validation/mAP50-95"
        last_epoch = 0
        if tag in events.Tags()["scalars"]:
            last_epoch = max(point.step for point in events.Scalars(tag))

        with SummaryWriter(log_dir=str(directory)) as writer:
            while True:
                if not history_path.is_file() or history_path.stat().st_ino != source_inode:
                    print("The training CSV was replaced. Restart the monitor for the new run.")
                    return
                previous_epoch = last_epoch
                for row in read_history(history_path):
                    epoch = int(row["epoch"])
                    if epoch > last_epoch:
                        log_training_metrics(writer, row, row, epoch)
                        last_epoch = epoch
                if last_epoch > previous_epoch:
                    writer.flush()
                    print(f"Preview updated through epoch {last_epoch}.", flush=True)
                if last_epoch >= total_epochs or final_plot.is_file():
                    print(f"Preview complete through epoch {last_epoch}.", flush=True)
                    return
                sleep(5)


def plot_history(history_path, directory):
    history = read_history(history_path)
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [loss_values(row, "train/")["total"] for row in history]
    val_loss = [loss_values(row, "val/")["total"] for row in history]

    directory.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(figure)
    loss_plot, score_plot = figure.subplots(2, 1, sharex=True)
    loss_plot.plot(epochs, train_loss, label="Training")
    loss_plot.plot(epochs, val_loss, label="Validation")
    loss_plot.set_ylabel("Total reported loss")
    loss_plot.legend()

    scores = [validation_scores(row) for row in history]
    for key in scores[0]:
        score_plot.plot(epochs, [row[key] for row in scores], label=key)
    score_plot.set_xlabel("Epoch")
    score_plot.set_ylabel("Validation score")
    score_plot.set_ylim(-0.02, 1.02)
    score_plot.legend()
    figure.savefig(directory / "training.png", dpi=150)


def log_test_results(directory, report, epoch):
    # Use a separate TensorBoard run so reevaluating a checkpoint is visible.
    with SummaryWriter(log_dir=str(directory)) as writer:
        log_scalars(writer, "test/loss", report["loss"], epoch)
        log_scalars(writer, "test", report["scores"], epoch)
        for name, scores in report["classes"].items():
            log_scalars(writer, f"test/classes/{name}", scores, epoch)


if __name__ == "__main__":
    try:
        monitor_completed_epochs(
            config.RUN_DIR / "results.csv",
            config.TENSORBOARD_DIR / "completed_epochs",
            config.PLOTS_DIR / "training.png",
            config.EPOCHS,
        )
    except KeyboardInterrupt:
        print("Completed-epoch monitor stopped.")
