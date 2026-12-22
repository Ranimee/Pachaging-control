"""Equipment I/O. Only a recorded-event version exists until the scanner, printer and LEPS interfaces are known."""

import csv
from collections import defaultdict
from pathlib import Path


def read_events(path, scenario):
    """Scanner, printer, operator and supervisor events for one scenario, grouped by video frame."""
    events = defaultdict(list)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scenario"] == scenario:
                events[int(row["frame"])].append(row)
    return events


def send_event(controller, event, frame):
    """Route one recorded event to the controller, as live scanner or printer drivers would."""
    kind = event["event"]
    if kind == "scan":
        return controller.on_scan(frame, event["scan_id"], event["kind"], event["barcode"])
    if kind == "print":
        return controller.on_print(event["job_harness"], event["barcode"])
    if kind == "cancel":
        return controller.on_cancel()
    if kind == "supervisor":
        return controller.on_supervisor(event["kind"])
    if kind == "check":
        return controller.state.value
    raise ValueError(f"Unknown event type {kind!r} at frame {frame}.")
