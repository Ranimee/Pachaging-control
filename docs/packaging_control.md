# Packaging control: scanner locking and process tracking

This is the design of the controller that `shadow_test.py` runs on the recorded video. It replaces the earlier sequence in [packaging_design.md](packaging_design.md), which is kept for its annotation notes and history.

## Goal

**One label per package.** An operator must not be able to print a second label, or get a label before the package is ready. Each outer bag gets exactly three accepted scans:

| Scan | What is scanned | Effect |
| --- | --- | --- |
| 1 | Harness barcode | One print job for this harness. Scanner locks until the label is printed. |
| 2 and 3, either order | The printed label, and the same harness again | Match the label to the harness. After both, the scanner locks for the rest of the package. |

The camera then has to see the label seated in the outer bag's pocket and the finished bag leave the bench before the next harness can be scanned. A label's identity comes from the scans: one scan 1 produces one print, so the camera only has to confirm placement, not read the label.

Two operating rules come from the workstation:

- Scans may overlap with fitting the last inner sleeve. That is normal and allowed.
- Sleeves and bags are identified by their **purpose**, not their color. An inner sleeve covers a branch of the harness; the outer bag is the one with the label pocket. Both come in many colors.

## Modules

| Module | Responsibility |
| --- | --- |
| [`evidence.py`](../evidence.py) | Turns per-frame detections into steady signals |
| [`package_controller.py`](../package_controller.py) | State machine and all scan decisions |
| [`equipment.py`](../equipment.py) | Scanner, printer, cancel and supervisor events. Currently replays a CSV; live drivers will replace it |
| [`shadow_test.py`](../shadow_test.py) | Replays the video through the controller and checks every decision |

## Camera evidence

A single frame never changes the state. `EvidenceTracker` derives three signals from the V3 model's four classes:

| Signal | Definition | Default |
| --- | --- | --- |
| `harness_present` | `KSK` or `packaging_material` detected in the frame | — |
| `label_seated` | `pocket_with_label` in at least N frames of the last W seconds | N = 5, W = 2 s |
| `station_empty` | No detection of any class for T seconds | T = 1 s |

## States

```text
                 harness seen                 scan 1 (harness)
 wait_for_harness ───────────► ready_for_harness_scan ──────────► wait_for_print
        ▲          ◄─────────── (bench empty)                         │ printer confirms label
        │                                                             ▼
        │  bench empty         label seated              scans 2+3
 wait_for_clear_station ◄──── wait_for_seated_label ◄──── verify_label_and_harness
```

| State | Scanner | Next |
| --- | --- | --- |
| `wait_for_harness` | locked | harness appears → `ready_for_harness_scan` |
| `ready_for_harness_scan` | **open** | harness scan → `wait_for_print`; bench empty → `wait_for_harness` |
| `wait_for_print` | locked | print confirmed → `verify_label_and_harness`; 30 s timeout → `hold` |
| `verify_label_and_harness` | **open** | label and same harness both scanned → `wait_for_seated_label` |
| `wait_for_seated_label` | locked | label seated → `wait_for_clear_station` |
| `wait_for_clear_station` | locked | bench empty → package complete → `wait_for_harness` |
| `hold` | locked | supervisor `resume` or `abort` |

### Holds

| Reason | When |
| --- | --- |
| `print_timeout` | No print confirmation within 30 s of scan 1 |
| `package_removed_before_verification` | Bench empties while waiting for the print or for scans 2 and 3 |
| `package_removed_without_seated_label` | Bench empties before the label is seen in the pocket |
| `too_many_wrong_scans` | Third wrong barcode during verification |
| `operator_cancelled` | Cancel after scan 1, when a label already exists |

`resume` returns to the state the hold came from, except after a print timeout: reprinting the same job needs the printer interface. `abort` resets the cycle; in production it must also void the label in LEPS and the label must be collected.

### Scan rules

- Every scanner event carries an ID. An ID seen before returns `ignored_duplicate_event` and changes nothing.
- A scan while the scanner is locked returns `rejected_scanner_locked`. It can never reach the printer.
- In `verify_label_and_harness` only the label printed for this package and the harness from scan 1 are accepted, each once. Anything else is `rejected_wrong_barcode`.

## Results on the recorded video

Detections come from the V3 `best_pocket.pt` model on `WIN_20261029_12_15_46_Pro.mp4` (5:22, two cycles, never used for training). Scanner and printer times were read from the video because the barcode values are not visible in it.

| Cycle | Scan 1 | Label printed | Label scan | Harness rescan | Label seated | Package complete |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 02:05.1 | 02:11.8 | 02:16.4 | 02:17.4 | ≈ 02:27 | after the bag leaves at ≈ 02:29 |
| 2 | 04:45.9 | 04:52.4 | 04:58.3 | 05:00.0 | ≈ 05:18 | after the bag leaves at ≈ 05:21 |

All five scenarios produce the expected decision for every event. The decision logs are in [`runs/shadow_test/`](../runs/shadow_test/) and the overlay videos in [`runs/shadow_test/videos/`](../runs/shadow_test/videos/).

| Scenario | What it tests | Result |
| --- | --- | --- |
| `real` | Both cycles as recorded | 3 scans accepted per package, one label each, both packages complete |
| `misuse` | Rescan for a second label, wrong label, other harness, duplicate event, fourth scan, scan during insertion, next harness before the bench is clear, old label reused | All rejected; still one label per package |
| `early_scan` | Scan 1 at 00:50 with a sleeve still open | Accepted (known gap, below); print never arrives → hold → abort → normal cycle |
| `label_never_seated` | Seated-label detections hidden | Bag leaves → hold; the next harness is refused |
| `bag_removed_early` | Bag taken away before scans 2 and 3 | Hold → abort → normal cycle |

## Known gaps

1. **Scan 1 opens as soon as a harness is on the bench.** The four-class model has one `packaging_material` class for sleeves and bags, so it cannot tell whether the sleeves are finished, and `early_scan` is accepted.
2. **A packed bag can be shown to get a label.** Nothing yet checks that a sleeved harness actually went into this outer bag.
3. **`label_seated` fires slightly early in cycle 2** (≈ 05:18.1, while the label is still being pushed in).
4. **One recording.** All numbers come from one video with two cycles.

## Next step: five-class model (V5)

V5 splits `packaging_material` into `inner_sleeve` and `outer_bag` and randomizes hue fully so colors do not decide the class. It is trained ([run](../runs/pocket_detection_v5/)) but not yet evaluated on the video. With it the controller will require, after scan 3:

1. the sleeved harness on the open outer bag (`inner_sleeve` and `outer_bag` together) for about 1 s,
2. the bag closed (`outer_bag` without visible `inner_sleeve`) for about 1 s,
3. the label seated,
4. the bag gone and the bench clear.

A missing or out-of-order step leads to `hold`. This closes gaps 1 and 2.

## Production integration (open)

The scanner, printer and LEPS interfaces are not confirmed. Two options:

- **Hardware lock:** the controller enables the scanner trigger only in `ready_for_harness_scan` and `verify_label_and_harness`.
- **Software gate:** every decode goes through `PackageController.on_scan` before it reaches the printer or LEPS, and only accepted scans are forwarded.

Either way the barcode type (harness or label) should come from the barcode format, and the printer or LEPS must confirm which label it printed for which harness (`on_print`).
