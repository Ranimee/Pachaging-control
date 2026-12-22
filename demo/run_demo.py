"""Hardware-free smoke test with synthetic detector evidence and barcode events."""
from pathlib import Path
import sys

# Allow execution from the repository root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import Evidence
from package_controller import PackageController

def run_demo():
    controller = PackageController(print_timeout_frames=30)
    rows = []
    def step(description, operation, expected):
        result = operation()
        assert result == expected, (description, result, expected)
        rows.append((description, result, controller.state.value, controller.scan_enabled))
    step("Empty workstation", lambda: controller.on_frame(Evidence(0, False, False, True)), None)
    step("KSK detected (readiness not yet verified)", lambda: controller.on_frame(Evidence(1, True, False, False)), "harness_present_scan_1_enabled")
    step("Scan 1: harness A", lambda: controller.on_scan(2, "s1", "harness", "DEMO-A"), "accepted_scan_1_print_requested")
    step("Extra scan while printing", lambda: controller.on_scan(3, "s2", "harness", "DEMO-B"), "rejected_scanner_locked")
    step("Simulated print confirmation", lambda: controller.on_print("DEMO-A", "LABEL-A"), "label_printed_verify_enabled")
    step("Wrong label", lambda: controller.on_scan(4, "s3", "label", "LABEL-B"), "rejected_wrong_barcode")
    step("Scan 2: matching label", lambda: controller.on_scan(5, "s4", "label", "LABEL-A"), "accepted_scan_2")
    step("Scan 3: matching harness", lambda: controller.on_scan(6, "s5", "harness", "DEMO-A"), "accepted_scan_3_scanner_locked")
    step("Label seated (synthetic evidence)", lambda: controller.on_frame(Evidence(7, True, True, False)), "label_seated")
    step("Workstation clear", lambda: controller.on_frame(Evidence(8, False, False, True)), "package_complete_next_label_unlocked")
    step("Next KSK detected", lambda: controller.on_frame(Evidence(9, True, False, False)), "harness_present_scan_1_enabled")
    step("Scan 1: second harness", lambda: controller.on_scan(10, "s6", "harness", "DEMO-B"), "accepted_scan_1_print_requested")
    step("Package removed before verification", lambda: controller.on_frame(Evidence(11, False, False, True)), "hold_package_removed_before_verification")
    step("Scan attempted during hold", lambda: controller.on_scan(12, "s7", "harness", "DEMO-C"), "rejected_scanner_locked")
    return rows

if __name__ == "__main__":
    for description, decision, state, enabled in run_demo():
        print(f"{description:43} | {'OPEN' if enabled else 'LOCKED':6} | {state} | {decision or '-'}")
    print("All 14 synthetic checks passed.")
