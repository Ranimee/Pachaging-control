"""Turn per-frame detector results into steady workstation evidence for the package controller."""

import csv
from collections import deque
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("KSK", "packaging_material", "pocket_empty", "pocket_with_label")


@dataclass
class Evidence:
    frame: int
    harness_present: bool  # A harness or packaging material is visible.
    label_seated: bool  # Enough seated-label detections in the recent window.
    station_empty: bool  # Nothing detected for the required number of frames in a row.


class EvidenceTracker:
    """Smooth single-frame detections so one missed or false frame cannot change the state."""

    def __init__(self, seated_window, seated_min, empty_frames, hide_seated=False):
        self.recent_seated = deque(maxlen=seated_window)
        self.seated_min = seated_min
        self.empty_frames = empty_frames
        self.hide_seated = hide_seated  # Simulates a detector that never sees the seated label.
        self.empty_run = 0

    def update(self, frame, scores):
        visible = {name: scores[name] > 0 for name in CLASSES}
        if self.hide_seated:
            visible["pocket_with_label"] = False
        self.recent_seated.append(visible["pocket_with_label"])
        self.empty_run = 0 if any(visible.values()) else self.empty_run + 1
        return Evidence(
            frame=frame,
            harness_present=visible["KSK"] or visible["packaging_material"],
            label_seated=sum(self.recent_seated) >= self.seated_min,
            station_empty=self.empty_run >= self.empty_frames,
        )


def read_scores(path):
    """Read predictions.csv from test.py: one row per frame, 0 means no detection at the saved threshold."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield int(row["frame"]), {name: float(row[name]) for name in CLASSES}
