"""Replay packaging decisions with explicit evidence inputs and no hardware connection."""

import csv
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class State(str, Enum):
    IDLE = "idle"
    PACKING = "packing"
    READY = "ready_to_scan"
    LABEL = "waiting_for_label"
    SCAN_LABEL = "ready_to_scan_printed_label"
    SCAN_HARNESS = "ready_to_rescan_harness"
    REMOVAL = "waiting_for_removal"
    CLEAR = "waiting_for_clear_station"
    HOLD = "hold"


@dataclass
class SequenceController:
    state: State = State.IDLE
    bag_id: str = ""
    ksk_id: str = ""
    expected_label: str = ""

    @property
    def scan_enabled(self):
        return self.state == State.READY

    def apply(self, event):
        """Apply one event and return the decision for the replay log."""
        kind, bag = event["event"], event["bag_id"]
        if kind == "bag_arrived":
            if self.state != State.IDLE or not bag:
                return "blocked_active_cycle"
            self.bag_id = bag
            self.state = State.PACKING
            return "cycle_started"

        if not self.bag_id or bag != self.bag_id:
            return "blocked_bag_mismatch"

        if kind in ("pack_ready", "readiness_lost"):
            if self.state not in (State.PACKING, State.READY):
                return "blocked_sequence"
            self.state = State.READY if kind == "pack_ready" else State.PACKING
            return "scan_enabled" if self.scan_enabled else "scan_disabled"

        if kind == "scan":
            if not self.scan_enabled or not event["ksk_id"]:
                return "scan_blocked"
            self.ksk_id = event["ksk_id"]
            self.state = State.LABEL
            return "scan_accepted"

        if kind == "print_job":
            return self.bind_print_job(event)

        if kind == "label_observed":
            return self.check_label(event)

        if kind == "bag_removed":
            if self.state == State.CLEAR:
                return "removal_already_recorded"
            if self.state != State.REMOVAL:
                self.state = State.HOLD
                return "held_early_removal"
            self.state = State.CLEAR
            return "removal_recorded"

        if kind == "station_clear":
            if self.state != State.CLEAR:
                return "blocked_sequence"
            self.state = State.IDLE
            self.bag_id = self.ksk_id = self.expected_label = ""
            return "cycle_complete"

        raise ValueError(f"Unknown replay event: {kind}")

    def bind_print_job(self, event):
        label = event["expected_label"]
        if self.state != State.LABEL or event["ksk_id"] != self.ksk_id or not label:
            return "blocked_print_job"
        if self.expected_label and self.expected_label != label:
            return "blocked_print_job"
        self.expected_label = label
        return "print_job_recorded"

    def check_label(self, event):
        if self.state not in (State.LABEL, State.REMOVAL) or not self.expected_label:
            return "blocked_sequence"
        self.state = State.LABEL
        if event["seated"] != "1" or not event["observed_label"]:
            return "blocked_label_unconfirmed"
        if event["observed_label"] != self.expected_label:
            return "blocked_label_mismatch"
        self.state = State.REMOVAL
        return "label_verified"


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass
class ThreeScanController(SequenceController):
    """Allow the initial harness scan and two barcode verification scans."""

    seen_scan_ids: set[str] = field(default_factory=set)

    @property
    def scan_enabled(self):
        return self.state in (State.READY, State.SCAN_LABEL, State.SCAN_HARNESS)

    def apply(self, event):
        kind = event["event"]
        if (kind == "readiness_lost" and self.bag_id and event["bag_id"] == self.bag_id
                and self.state in (State.SCAN_LABEL, State.SCAN_HARNESS)):
            self.state = State.HOLD
            return "held_readiness_lost"
        if kind == "scan":
            return self.accept_scan(event)
        if kind == "print_job":
            if not self.bag_id or event["bag_id"] != self.bag_id:
                return "blocked_bag_mismatch"
            if self.expected_label:
                return "blocked_print_job"
            decision = self.bind_print_job(event)
            if decision == "print_job_recorded":
                self.state = State.SCAN_LABEL
            return decision
        return super().apply(event)

    def accept_scan(self, event):
        event_id = event["scan_event_id"]
        if not event_id or event_id in self.seen_scan_ids:
            return "scan_blocked_duplicate"
        self.seen_scan_ids.add(event_id)
        if not self.bag_id or event["bag_id"] != self.bag_id:
            return "blocked_bag_mismatch"
        if not self.scan_enabled:
            return "scan_blocked"

        scan_type, barcode = event["scan_type"], event["barcode"]
        if self.state == State.READY:
            if scan_type != "harness" or not barcode:
                return "scan_blocked_unexpected_barcode"
            self.ksk_id = barcode
            self.state = State.LABEL
            return "scan_1_accepted"
        if self.state == State.SCAN_LABEL:
            if scan_type != "label" or barcode != self.expected_label:
                return "scan_blocked_unexpected_barcode"
            self.state = State.SCAN_HARNESS
            return "scan_2_accepted"
        if scan_type != "harness" or barcode != self.ksk_id:
            return "scan_blocked_unexpected_barcode"
        self.state = State.LABEL
        return "scan_3_accepted"

    def check_label(self, event):
        if event["harness_inside"] != "1":
            if self.state == State.REMOVAL:
                self.state = State.LABEL
            return "blocked_harness_unconfirmed"
        return super().check_label(event)


def replay(events_path, scores_path, output_path):
    events = read_rows(events_path)
    if not events:
        raise ValueError(f"No replay events in {events_path}.")
    scores = {row["frame"]: row for row in read_rows(scores_path)}
    classes = ("KSK", "packaging_material", "pocket_empty", "pocket_with_label")
    controller = ThreeScanController() if "scan_type" in events[0] else SequenceController()
    output = []
    for event in events:
        decision = controller.apply(event)
        frame_scores = scores.get(event["frame"], {})
        output.append({**event, "decision": decision, "state": controller.state.value,
                       "scan_enabled": int(controller.scan_enabled),
                       **{name: frame_scores.get(name, "") for name in classes}})

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    mismatches = [row for row in output if row["decision"] != row["expected_decision"]
                  or str(row["scan_enabled"]) != row["expected_scan_enabled"]]
    if mismatches:
        raise AssertionError(f"{len(mismatches)} unexpected decisions. Review {output_path}.")
    print(f"Verified {len(output)} replay events. Decisions saved to {output_path}.")
    return output
