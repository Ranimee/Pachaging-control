"""Compare experiment histories and completed validation or test reports."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import config
from metrics import loss_values
from reporting import pocket_f1, read_history


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_settings(run):
    args = run / "args.yaml"
    settings = yaml.safe_load(args.read_text(encoding="utf-8")) if args.is_file() else {}
    settings = {**(settings or {}), **read_json(run / "config_snapshot.json")}

    # Older runs may record unresolved auto settings in args.yaml.
    weights = run / "weights" / "best.pt"
    if settings.get("optimizer") == "auto" and weights.is_file():
        from ultralytics.nn.tasks import load_checkpoint

        _, checkpoint = load_checkpoint(weights, device="cpu")
        for key in ("optimizer", "lr0"):
            value = checkpoint.get("train_args", {}).get(key)
            if value is not None:
                settings[key] = value
    return settings


def metric(value):
    return f"{value:.4f}" if value is not None else "—"


def ap_pair(row):
    if not row:
        return "—"
    return f"{metric(row.get('mAP50'))} / {metric(row.get('mAP50-95'))}"


def test_columns(run):
    columns = {"Test AP50 / AP50–95": [], "Test outer-bag S1 AP": [], "Test outer-bag S2 AP": []}
    for path in sorted((run / "eval_test").glob("*/summary.json")):
        result = read_json(path)
        if result.get("split") != "test":
            continue
        checkpoint = path.parent.name
        by_section = {r["section"]: r for r in result.get("outer_bag_by_section", [])}
        columns["Test AP50 / AP50–95"].append(f"{checkpoint}: {ap_pair(result)}")
        for section in (1, 2):
            columns[f"Test outer-bag S{section} AP"].append(f"{checkpoint}: {ap_pair(by_section.get(section))}")
    return {column: ", ".join(values) or "—" for column, values in columns.items()}


def pink_comparison(run):
    path = run / "eval_pink"
    if not path.is_dir():
        return []
    lines = ["", "## Pink holdout", "",
             "The second reinsertion shares the same recording, bag and workstation as the added training images.",
             "The candidate was selected using the original blue validation set.", "",
             "| Scope | Checkpoint | Class | Detected / labeled | False positives | Precision | Recall |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("baseline", "V3"), ("candidate", "V4")):
        report = read_json(path / key / "summary.json")
        scopes = [("Whole holdout", report["fixed_scores"])]
        if "held_out_insertion" in report:
            scopes.append(("Second reinsertion", report["held_out_insertion"]["scores"]))
        for scope, scores in scopes:
            for name, row in scores.items():
                tp, fp, fn = (row[k] for k in ("true_positives", "false_positives", "false_negatives"))
                precision = f"{row['precision']:.1%}" if tp + fp else "—"
                recall = f"{row['recall']:.1%}" if tp + fn else "—"
                lines.append(f"| {scope} | {label} epoch {report['checkpoint_epoch']} | `{name}` | "
                             f"{tp} / {tp + fn} | {fp} | {precision} | {recall} |")
    return lines


def compare_run(run, history):
    settings = run_settings(run)
    best = max(history, key=lambda row: (row["metrics/mAP50-95(B)"], row["epoch"]))
    val = read_json(run / "eval_val" / "best" / "summary.json")
    fixed = val.get("fixed_scores", {}).get("overall", {})
    ap = {row["class"]: row["mAP50-95"] for row in val.get("ap", [])}
    return {
        "Run": run.name,
        "Model": Path(settings["model"]).name if settings.get("model") else "—",
        "imgsz": settings.get("imgsz", "—"),
        "Batch": settings.get("batch", "—"),
        "Optimizer": settings.get("optimizer", "—"),
        "LR0": settings.get("lr0", "—"),
        "Cosine LR": settings.get("cos_lr", "—"),
        "Stride": settings.get("train_frame_stride", 1),
        "Flip LR": settings.get("fliplr", "—"),
        "Epochs": int(history[-1]["epoch"]),
        "Best epoch": val.get("checkpoint_epoch") or int(best["epoch"]),
        "Best val mAP50": metric(val.get("mAP50", best["metrics/mAP50(B)"])),
        "Best val mAP50–95": metric(val.get("mAP50-95", best["metrics/mAP50-95(B)"])),
        "Last-10 mean val mAP50–95": metric(mean(row["metrics/mAP50-95(B)"] for row in history[-10:])),
        "Native P": metric(val.get("native_precision", best.get("metrics/precision(B)"))),
        "Native R": metric(val.get("native_recall", best.get("metrics/recall(B)"))),
        "Fixed P": metric(fixed.get("precision")),
        "Fixed R": metric(fixed.get("recall")),
        "Fixed F1": metric(fixed.get("f1")),
        "KSK AP50–95": metric(ap.get("KSK")),
        "Inner-sleeves AP50–95": metric(ap.get("Inner-sleeves")),
        "outer-bag AP50–95": metric(ap.get("outer-bag")),
        "Val confidence": val.get("selected_confidence", "—"),
        "Final val cls loss": metric(history[-1].get("val/cls_loss")),
        **test_columns(run),
    }


def pocket_comparison(baseline, run):
    """Compare both checkpoints at fixed confidence on the preserved validation set."""
    lines = [
        "# Pocket detection comparison", "",
        f"Baseline `{baseline.name}` and updated `{run.name}` used the same validation frames and annotations.",
        "Counts match boxes at ProbIoU 0.50. AP50–95 summarizes the precision–recall curve.", "",
    ]
    checkpoints = [("best", (baseline, run)), ("last", (baseline, run))]
    if (run / "eval_val" / "best_pocket" / "summary.json").is_file():
        sources = tuple(source for source in (baseline, run)
                        if (source / "eval_val" / "best_pocket" / "summary.json").is_file())
        checkpoints.append(("best_pocket", sources))
    for checkpoint, sources in checkpoints:
        lines.extend((f"## {checkpoint.replace('_', ' ').capitalize()} checkpoints", "",
                      "| Run | Epoch | Confidence | Class | Detected / labeled | False positives | Precision | Recall | AP50–95 |",
                      "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"))
        for source in sources:
            directory = source / "eval_val" / checkpoint
            summary = read_json(directory / "summary.json")
            ap = {row["class"]: row["mAP50-95"] for row in summary["ap"]}
            with (directory / "confidence_sweep.csv").open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    name, confidence = row["class"], float(row["confidence"])
                    if confidence != config.CONFIDENCE_THRESHOLD and not (confidence == 0.05 and name.startswith("pocket_")):
                        continue
                    tp, fp, fn = (int(row[key]) for key in ("true_positives", "false_positives", "false_negatives"))
                    precision = f"{float(row['precision']):.1%}" if tp + fp else "—"
                    recall = f"{float(row['recall']):.1%}"
                    average_precision = f"{ap[name]:.1%}" if ap[name] is not None else "—"
                    lines.append(f"| `{source.name}` | {summary['checkpoint_epoch']} | {confidence:.2f} | `{name}` | "
                                 f"{tp} / {tp + fn} | {fp} | {precision} | {recall} | {average_precision} |")
        lines.append("")

    lines.extend(("## Loss at the final epoch", "", "| Run | Epoch | Training loss | Validation loss |",
                  "| --- | ---: | ---: | ---: |"))
    for source in (baseline, run):
        row = read_history(source / "results.csv")[-1]
        train_loss = loss_values(row, "train/")["total"]
        val_loss = loss_values(row, "val/")["total"]
        lines.append(f"| `{source.name}` | {int(row['epoch'])} | {train_loss:.4f} | {val_loss:.4f} |")
    lines.extend(("", f"## Highest seated-label F1 at {config.CONFIDENCE_THRESHOLD:.2f} confidence", "",
                  "| Run | Epoch | Seated-label precision | Seated-label recall | F1 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for source in (baseline, run):
        row = max(read_history(source / "results.csv"), key=lambda row: (
            pocket_f1(row, "pocket_with_label"), pocket_f1(row, "pocket_empty")))
        lines.append(f"| `{source.name}` | {int(row['epoch'])} | "
                     f"{row['detection/pocket_with_label/precision']:.1%} | "
                     f"{row['detection/pocket_with_label/recall']:.1%} | {pocket_f1(row, 'pocket_with_label'):.1%} |")

    lines.extend(("", "The seated-label validation annotations cover one independent insertion sequence."))
    lines.extend(pink_comparison(run))
    test = read_json(run / "eval_test" / config.TEST_WEIGHTS.stem / "summary.json")
    if test:
        lines.extend(("", "## Reserved test split", "",
                      f"Epoch {test['checkpoint_epoch']} at {test['selected_confidence']:.2f} confidence on "
                      f"{test['images']} images. Total test loss {test['loss']['total']:.4f}.", "",
                      f"Overall detection Jaccard {test['fixed_scores']['overall']['jaccard']:.1%}.", "",
                      "| Class | Detected / labeled | False positives | Precision | Recall | AP50–95 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"))
        for row in test["ap"]:
            name = row["class"]
            scores = test["fixed_scores"][name]
            tp, fp = scores["true_positives"], scores["false_positives"]
            precision = f"{scores['precision']:.1%}" if tp + fp else "—"
            recall = f"{scores['recall']:.1%}" if row["targets"] else "—"
            ap = f"{row['mAP50-95']:.1%}" if row["mAP50-95"] is not None else "—"
            lines.append(f"| `{name}` | {tp} / {row['targets']} | {fp} | {precision} | {recall} | {ap} |")
    path = run / "comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved comparison to {path}")


def main():
    runs = ROOT / "runs"
    if config.COMPARISON_RUN:
        pocket_comparison(runs / config.COMPARISON_RUN, config.RUN_DIR)
        return
    rows = []
    for history in sorted(runs.glob("*/results.csv")):
        epochs = read_history(history)
        if epochs:
            rows.append(compare_run(history.parent, epochs))
    if not rows:
        raise FileNotFoundError(f"No completed epoch records under {runs}.")
    columns = list(rows[0])
    lines = [
        "# Experiment comparison", "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows)
    lines.extend(("", "Fixed scores use the confidence selected on validation. Section AP pairs are AP50 / AP50–95."))
    table = "\n".join(lines) + "\n"
    path = runs / "comparison.md"
    path.write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
