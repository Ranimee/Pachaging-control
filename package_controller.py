"""One label per package: three accepted scans per outer bag, and no new label until the package is finished."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class State(str, Enum):
    WAIT_HARNESS = "wait_for_harness"
    READY = "ready_for_harness_scan"
    WAIT_PRINT = "wait_for_print"
    VERIFY = "verify_label_and_harness"
    PACKING = "wait_for_seated_label"
    WAIT_CLEAR = "wait_for_clear_station"
    HOLD = "hold"


@dataclass
class PackageController:
    print_timeout_frames: int
    max_wrong_scans: int = 3
    state: State = State.WAIT_HARNESS
    harness_id: str = ""
    expected_label: str = ""
    label_ok: bool = False
    harness_ok: bool = False
    wrong_scans: int = 0
    print_requested_at: int = -1
    held_from: State | None = None
    hold_reason: str = ""
    seen_scan_ids: set = field(default_factory=set)

    @property
    def scan_enabled(self):
        return self.state in (State.READY, State.VERIFY)

    def on_frame(self, ev):
        """Apply camera evidence. Returns a decision when the state changes, otherwise None."""
        if self.state == State.WAIT_HARNESS and ev.harness_present:
            self.state = State.READY
            return "harness_present_scan_1_enabled"
        if self.state == State.READY and ev.station_empty:
            self.state = State.WAIT_HARNESS
            return "harness_left_scanner_locked"
        if self.state == State.WAIT_PRINT and ev.frame - self.print_requested_at > self.print_timeout_frames:
            return self.hold("print_timeout")
        if self.state in (State.WAIT_PRINT, State.VERIFY) and ev.station_empty:
            return self.hold("package_removed_before_verification")
        if self.state == State.PACKING and ev.label_seated:
            self.state = State.WAIT_CLEAR
            return "label_seated"
        if self.state == State.PACKING and ev.station_empty:
            return self.hold("package_removed_without_seated_label")
        if self.state == State.WAIT_CLEAR and ev.station_empty:
            self.reset()
            return "package_complete_next_label_unlocked"
        return None

    def on_scan(self, frame, scan_id, kind, barcode):
        """kind is 'harness' or 'label'. A real station would derive it from the barcode format."""
        if scan_id in self.seen_scan_ids:
            return "ignored_duplicate_event"
        self.seen_scan_ids.add(scan_id)
        if not self.scan_enabled:
            return "rejected_scanner_locked"

        if self.state == State.READY:
            if kind != "harness" or not barcode:
                return "rejected_not_a_harness"
            self.harness_id = barcode
            self.print_requested_at = frame
            self.state = State.WAIT_PRINT
            return "accepted_scan_1_print_requested"

        # VERIFY: the label and the harness rescan can come in either order, each once.
        if kind == "label" and barcode == self.expected_label and not self.label_ok:
            self.label_ok = True
        elif kind == "harness" and barcode == self.harness_id and not self.harness_ok:
            self.harness_ok = True
        else:
            self.wrong_scans += 1
            if self.wrong_scans >= self.max_wrong_scans:
                self.hold("too_many_wrong_scans")
            return "rejected_wrong_barcode"
        if self.label_ok and self.harness_ok:
            self.state = State.PACKING
            return "accepted_scan_3_scanner_locked"
        return "accepted_scan_2"

    def on_print(self, job_harness, label):
        """Printer or LEPS confirms which label was printed for which harness."""
        if self.state != State.WAIT_PRINT or job_harness != self.harness_id or not label:
            return "rejected_print_confirmation"
        self.expected_label = label
        self.state = State.VERIFY
        return "label_printed_verify_enabled"

    def on_cancel(self):
        """Operator cancel. Before scan 1 nothing is printed; afterwards a label exists, so a supervisor decides."""
        if self.state in (State.WAIT_HARNESS, State.READY):
            return "cancel_nothing_to_undo"
        if self.state == State.HOLD:
            return "cancel_already_on_hold"
        return self.hold("operator_cancelled")

    def on_supervisor(self, action):
        """'resume' returns to the held state. 'abort' voids the label in LEPS, the label is collected, cycle resets."""
        if self.state != State.HOLD:
            return "rejected_not_on_hold"
        if action == "resume":
            if self.held_from == State.WAIT_PRINT:
                return "rejected_resume_print_missing"  # Reprinting the same job needs the printer interface.
            self.state, self.held_from, self.hold_reason = self.held_from, None, ""
            return "supervisor_resumed"
        self.reset()
        return "supervisor_aborted_label_voided"

    def hold(self, reason):
        self.held_from, self.hold_reason, self.state = self.state, reason, State.HOLD
        return f"hold_{reason}"

    def reset(self):
        seen = self.seen_scan_ids
        self.__init__(self.print_timeout_frames, self.max_wrong_scans)
        self.seen_scan_ids = seen  # Scanner event IDs stay unique across packages.
