"""Replay the recorded video's detections and scanner events through the package controller, without hardware."""

import csv
import shutil
import subprocess
from pathlib import Path

from equipment import read_events, send_event
from evidence import EvidenceTracker, read_scores
from package_controller import PackageController

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "runs" / "pocket_detection_v3" / "eval_video" / "WIN_20261029_12_15_46_Pro"
SCORES = VIDEO_DIR / "predictions.csv"
VIDEO = VIDEO_DIR / "annotated.mp4"  # Detector boxes are already drawn on this copy. Any resolution works.
EVENTS = ROOT / "tests" / "fixtures" / "video_scan_events.csv"
OUTPUT_DIR = ROOT / "runs" / "shadow_test"
FPS = 29.904  # Frame rate of the recorded video.

SEATED_WINDOW_S = 2.0  # Look back this far for seated-label detections.
SEATED_MIN_FRAMES = 5  # Seated detections needed inside that window.
EMPTY_S = 1.0  # The bench must look empty this long to count as clear.
PRINT_TIMEOUT_S = 30.0

RENDER_VIDEOS = ("real", "misuse")  # Scenarios to write as videos with the controller overlay. () skips rendering.
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
VIDEO_SCALE = 0.5  # Half resolution keeps each video small.
DECISION_SHOWN_S = 4.0  # How long each decision stays on screen.
CANVAS = (1920, 1080)

# Scenario name -> hide every seated-label detection (simulates a detector that misses the label).
SCENARIOS = {
    "real": False,
    "misuse": False,
    "early_scan": False,
    "label_never_seated": True,
    "bag_removed_early": False,
}


def clock(frame):
    seconds = frame / FPS
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def snapshot(controller):
    accepted = bool(controller.harness_id) + controller.label_ok + controller.harness_ok
    return controller.state.value, controller.scan_enabled, accepted, int(bool(controller.expected_label))


def run(scenario, hide_seated, scores):
    tracker = EvidenceTracker(round(SEATED_WINDOW_S * FPS), SEATED_MIN_FRAMES, round(EMPTY_S * FPS), hide_seated)
    controller = PackageController(round(PRINT_TIMEOUT_S * FPS))
    events = read_events(EVENTS, scenario)
    log, failures, states = [], [], []
    for frame, frame_scores in scores:
        states.append(snapshot(controller))  # State shown on this frame, before its events apply.
        decision = controller.on_frame(tracker.update(frame, frame_scores))
        if decision:
            log.append({"frame": frame, "time": clock(frame), "source": "camera", "event": "",
                        "barcode": "", "decision": decision, "state": controller.state.value, "note": ""})
        for event in events.get(frame, []):
            decision = send_event(controller, event, frame)
            log.append({"frame": frame, "time": clock(frame), "source": event["source"], "event": event["event"],
                        "barcode": event["barcode"], "decision": decision, "state": controller.state.value,
                        "note": event["note"]})
            if decision != event["expected_decision"]:
                failures.append(f"{clock(frame)} {event['event']} {event['barcode']}: "
                                f"expected {event['expected_decision']}, got {decision}")
        states[-1] = snapshot(controller)
    return log, failures, states


def render(scenario, log, states):
    """Write the annotated video with the controller's status bar and recent decisions on top."""
    import cv2  # Only needed for rendering.

    source = cv2.VideoCapture(str(VIDEO))
    width, height = CANVAS  # The overlay is laid out for 1920 x 1080; smaller sources are scaled up first.
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = VIDEO_OUTPUT_DIR / f"{scenario}.mp4"
    size = (round(width * VIDEO_SCALE) // 2 * 2, round(height * VIDEO_SCALE) // 2 * 2)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is needed to write the videos. Install it or set RENDER_VIDEOS = ().")
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(path)],
        stdin=subprocess.PIPE)
    shown = round(DECISION_SHOWN_S * FPS)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for frame, (state, enabled, accepted, prints) in enumerate(states):
        ok, image = source.read()
        if not ok:
            break
        if image.shape[1::-1] != CANVAS:
            image = cv2.resize(image, CANVAS)
        if state == "hold":
            colour, scanner = (0, 140, 255), "HOLD - SUPERVISOR"
        elif enabled:
            colour, scanner = (0, 170, 0), "SCANNER OPEN"
        else:
            colour, scanner = (0, 0, 200), "SCANNER LOCKED"
        cv2.rectangle(image, (0, 0), (width, 110), (30, 30, 30), -1)
        cv2.rectangle(image, (0, 0), (470, 110), colour, -1)
        cv2.putText(image, scanner, (15, 68), font, 1.3, (255, 255, 255), 3)
        cv2.putText(image, f"{clock(frame)}   {scenario}", (490, 40), font, 0.9, (255, 255, 255), 2)
        cv2.putText(image, f"State: {state}", (490, 90), font, 0.9, (255, 255, 255), 2)
        cv2.putText(image, f"Scans accepted: {accepted}/3", (1250, 40), font, 0.9, (255, 255, 255), 2)
        cv2.putText(image, f"Labels printed this package: {prints}", (1250, 90), font, 0.9, (255, 255, 255), 2)
        recent = [row for row in log if 0 <= frame - row["frame"] < shown][-4:]
        for line, row in enumerate(recent):
            bad = row["decision"].startswith(("rejected", "hold", "ignored"))
            text = f"{row['time']}  {row['event'] or 'camera'} {row['barcode']} -> {row['decision']}"
            y = 160 + 50 * line
            cv2.rectangle(image, (0, y - 36), (1150, y + 12), (30, 30, 30), -1)
            cv2.putText(image, text, (15, y), font, 0.9, (80, 80, 255) if bad else (120, 255, 120), 2)
        encoder.stdin.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA).tobytes())
    source.release()
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit(f"ffmpeg could not write {path}.")
    return path


def main():
    scores = list(read_scores(SCORES))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total_failures = 0
    for scenario, hide_seated in SCENARIOS.items():
        log, failures, states = run(scenario, hide_seated, scores)
        path = OUTPUT_DIR / f"{scenario}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        prints = sum(row["decision"] == "accepted_scan_1_print_requested" for row in log)
        print(f"\n== {scenario}: {len(log)} decisions, {prints} print requests, {len(failures)} unexpected ==")
        for row in log:
            print(f"  {row['time']}  {row['source']:<14} {row['event']:<10} {row['barcode']:<6} "
                  f"-> {row['decision']}")
        for failure in failures:
            print(f"  UNEXPECTED {failure}")
        total_failures += len(failures)
        if scenario in RENDER_VIDEOS and not VIDEO.is_file():
            print(f"  Video skipped: {VIDEO} not found.")
        elif scenario in RENDER_VIDEOS:
            print(f"  Rendering video ...")
            print(f"  Video written to {render(scenario, log, states)}")
    print(f"\nDecision logs written to {OUTPUT_DIR}. Unexpected decisions: {total_failures}.")
    if total_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
