# KSK packaging verification design (earlier notes)

> The current controller is described in [packaging_control.md](packaging_control.md). This page keeps the pocket annotation rules, the first validation analysis, the video observations and the pilot plan. Its sequence section describes the earlier `sequence_controller.py`.

Use one overhead YOLO OBB model for KSK detection, packaging material tracking, and outer-bag pocket state. Keep the original CVAT annotations for `Inner-sleeves` and `outer-bag` and map both to `packaging_material` in the new training view. Add two classes that describe the visible pocket on the shipping bag.

## Pocket annotation rules

Draw a tight rotated box around the transparent pocket, including its border. Keep that box on the pocket as the state changes.

| Class | What to annotate | Reference |
| --- | --- | --- |
| `KSK` | The visible KSK | Existing KSK annotations |
| `packaging_material` | The sleeve or bag body | Existing sleeve and bag annotations |
| `pocket_empty` | The visible pocket when it is clearly empty | Frame `012505`. The loose printed label by the printer stays outside the pocket box. |
| `pocket_with_label` | The same pocket when the paper is clearly seated behind the transparent cover | Frame `012724`. The box includes the printed label and the pocket border. |

The current training annotations for both examples contain only one `outer-bag` box. Add pocket annotations across complete cycles, including cases where the label is on the bench, held above the pocket, or partially inserted. Annotate a clearly visible empty pocket even when a loose label is elsewhere in the image. When an obstruction, glare, a fold, a label resting over the pocket, or a frame edge makes the state ambiguous, leave the pocket state unassigned in the annotation workflow and treat it as a hold in the pilot. Track ambiguous frames explicitly for evaluation. Use unambiguous frames to train the two pocket-state classes. Preserve the bag-level annotation for tracking throughout a cycle.

On the production view, keep the full pocket in frame wherever the operator normally positions the bag. These two examples have the pocket against the top edge of the original image. Start with full overhead frames so the single model sees both the workstation and pocket. If recall is limited at the current 640-pixel input size, compare a larger input with the same validation cycles and measure GPU latency. [Ultralytics OBB documentation](https://docs.ultralytics.com/tasks/obb)

## What the validation showed

Experiment A’s existing checkpoint was evaluated on the same 858 validation frames. The same predictions and ground-truth boxes were matched at ProbIoU 0.50, first with the original class IDs and then with both material classes mapped to `packaging_material`. The rows below report material detections only.

| Confidence | Material labels | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| 0.05 | Sleeve and outer bag scored separately, then pooled | 60.6% | 84.8% | 70.7% |
| 0.05 | Shared packaging material | 68.3% | 95.6% | 79.7% |
| 0.25 | Sleeve and outer bag scored separately, then pooled | 61.5% | 68.3% | 64.7% |
| 0.25 | Shared packaging material | 85.1% | 94.5% | 89.6% |

At 0.25 confidence, the original `outer-bag` class produced 275 true positives and 381 false positives. The validation frames came from one recording, and all annotated outer bags in validation came from one section. Grouping checks how well the existing model finds material in this recording. A two-class model requires its own training and evaluation, and identifying the correct shipping bag requires separate evidence. The project test split was unused in this comparison. [Validation results](../runs/experiment_a/eval_val/best/material_grouping.json) · [Dataset audit](audit.md)

## Workstation sequence

Each package cycle has three accepted scanner events. Start the cycle when one harness enters the workstation. Track it through inner-sleeve packing, barcode verification, and outer-bag packing.

Inner sleeve color and outer bag shape can vary. For scan 1, verify that sleeves are fitted to the required sections of the active harness and that any required closures are secured, according to the work instruction for that harness. Wires or connectors can remain exposed where the work instruction allows it. The current `packaging_material` class reports material presence, so the scan gate also needs evidence that fitting is complete. For the first replay, mark the last required fitting action in the existing video wherever it is clearly visible.

| Stage | What opens the scan gate | What the controller accepts |
| --- | --- | --- |
| Scan 1 | All required inner sleeves are fitted to the active harness. | The harness barcode. Store the ID and request one print job. Close the gate while the job is pending. |
| Scan 2 | The printer or LEPS confirms the expected label for that cycle. | The matching printed label barcode. |
| Scan 3 | Scan 2 matched the expected label. | The same harness ID recorded at scan 1. Close the gate for the rest of the package cycle. |
| Finish | The matched harness is inside the outer bag and the matching label is visibly seated in its pocket. | Complete the cycle after removal and a clear station. Arm the next cycle when its own inner-sleeve readiness is verified. |

A wrong barcode, an out-of-order read, or a duplicate scanner event does not advance the sequence or issue another print job. Identify each actual scanner event separately so a retry of scan 1 cannot be counted as scan 3. The accepted scan count is three. A physical trigger lockout or a policy for counting rejected decode attempts depends on the station's scanner interface and work instruction. Route every accepted event through the controller before it can trigger printing or update LEPS.

### What the video supports

| Approximate time | What is visible |
| --- | --- |
| 01:44.931–01:46.099 | In cycle 1, the operators handle the blue sleeve near its opening, then shift to gathering the harness. This is a candidate readiness window. |
| 01:50–02:20 | The first harness is partly wrapped by 01:50 and is placed on the open blue bag around 02:00. Scanner handling and a loose printed label are visible before the outer bag is folded. |
| 04:45.737 | In cycle 2, the handheld scanner is aimed at the harness before the later sleeve adjustment. The video gives no accepted read or barcode value. |
| 04:48.377–04:49.449 | The operators handle the blue sleeve near the harness and then lift the sleeved branch. This is a candidate readiness window. |
| 04:58–05:00 | The scanner is near the loose printed label and is then aimed back toward the harness. |
| 05:07–05:20 | The second harness is moved onto the open bag and wrapped. The label is handled and inserted into the outer pocket before removal. |

The readiness review marks one clear open-sleeve example and one candidate completion window in each cycle. Verify with the workstation operator whether the last visible adjustment is required fitting or simple repositioning before using either window as a `pack_ready` label. The CSV uses zero-based frames and elapsed times from the source video. [Readiness annotations](../runs/shadow_replay/sleeve_readiness_annotations.csv) · [Cycle 1 frames](../runs/shadow_replay/sleeve_readiness_cycle_1.jpg) · [Cycle 2 frames](../runs/shadow_replay/sleeve_readiness_cycle_2.jpg)

The video shows scanner handling without revealing the decoded values, accepted reads, or the print job association. The active harness may already rest on an open outer bag while scanning. Define the first gate around completed inner sleeves, and distinguish an open bag used as a work surface from the final wrapped package. [First cycle](../runs/shadow_replay/three_scan_cycle_1.jpg) · [Second cycle](../runs/shadow_replay/three_scan_cycle_2.jpg)

V4 provides evidence of visible objects and pocket state. At 0.25 confidence, it reported packaging material in all 620 frames from 03560 through 04179 and reported no KSK in that interval, which includes the first scan and printing activity. Packaging material covers sleeves and outer bags in one class. It gives no completion signal for individual sleeves. At frame 09187, it reported an empty pocket at 0.87 while operators were still moving the harness onto the open bag. At frame 09444, it predicted a seated label while the paper was still outside the pocket. Use explicit readiness and final-packing evidence, and read the actual scanner and print events for the three barcode decisions. [Video evaluation and pocket examples](../runs/pocket_detection_v4/eval_video/WIN_20261029_12_15_46_Pro/comparison.md)

### Offline replay

The three-scan replay checks two package cycles using the recorded V4 scores and simulated readiness, print, barcode, and completed packing inputs. All 34 decisions and permission states matched expectations. Each cycle accepted exactly three reads. Early, repeated, mismatched, and fourth reads were blocked. Both cycles completed after removal and station clear. The replay tests the controller logic with explicit evidence. The earlier 35-event replay is a historical check of the original one-scan workflow. [Three-scan fixture](../tests/fixtures/three_scan_events.csv) · [Decision log](../runs/shadow_replay/three_scan_decisions.csv)

For live shadow testing, agree with the workstation operator on observable evidence that all required inner sleeves are fitted. Capture timestamped scanner decodes, printer or LEPS job events, and the video on the same clock. Check that the system would accept the three correct reads, block premature or extra reads, and hold packages with uncertain label placement. Confirm a recovery procedure for rejected scans or held cycles.

## Pilot

### Take 3 frames 012186 through 012724

The range spans 539 source frame numbers. The current Take 3 export contains 262 of those frames, all in the existing training split. Each has one `outer-bag` annotation and no pocket annotation. A visual sample shows one insertion sequence with many similar adjacent frames. Use this sequence for a first training trial after adding pocket annotations. Use separate cycles to measure how well the model handles bags and operators it has not seen.

| Example frames | What to look for |
| --- | --- |
| `012499`, `012505` | Empty pocket with a loose label on the workbench |
| `012616`, `012631`, `012656`, `012691` | Hand over the pocket, loose label held near it, or label being inserted. Use these to check that the system holds during ambiguous states. |
| `012696`, `012701`, `012715`, `012724` | Label seated in the pocket after the operator's hand moves away |
| `012729`, `012743`, `012771` | The bag starts moving and the pocket leaves view. The export continues through `012779` for this sequence. |

Start by annotating representative clear examples of each pocket state. Favor different views and conditions over near-duplicate frames. Add more complete cycles and hold out whole cycles for validation of the pocket classes. Keep the old benchmark splits intact.

### Workstation validation

Record a separate set of complete packaging cycles with sleeves and outer bags visible together. Include sleeves with no outer bag, an empty station, labels held over the pocket, incorrect labels inserted into the pocket, early and duplicate scans, unreadable barcodes, and bag movement or removal before verification. Vary printer and scanner positions across both pocket states so they cannot stand in for a seated label. Label empty, insertion, and seated examples across different bag positions and operators. Keep whole cycles together when assigning data splits. Run the proposed checks in shadow mode before letting them affect scans or LEPS. Count premature or wrong-label completions the system would allow, correct cycles it would block, and the extra time per cycle.

### Software, CVAT, and camera work

| Where | What can be done |
| --- | --- |
| Computer | Review the original 1920 × 1080 video in `ranim_all_frames_cvat_backup.zip` for additional usable cycles. Compare model input sizes, prepare whole-cycle splits, and score early and missed confirmations. The earlier tests found that shifting the same image and changing the input size recovered some detections. The final checkpoint still missed every held-out seated label. |
| CVAT | Keep the same four classes and review the pocket boxes on usable existing footage. Use `pocket_empty` or `pocket_with_label` when the state is clear. Mark partially inserted or obscured examples for review and use their timestamps to test that the workstation holds. Apply the same pocket outline rule to new footage. |
| Camera | Use the same overhead setup and typical bag placement to capture multiple blue-bag insertions. Include empty, paper held nearby, partial insertion, and seated views. Check visibility after the operator's hand clears. Adjust the framing if the pocket is clipped at that point. |

A sample across the 21,647-frame backup showed additional candidate empty-pocket footage with the blue and pink bags around `018000`–`018720`. These sampled frames are absent from the main Take 4 export. Review them at full resolution before adding pocket annotations. The sample confirmed the known blue-bag insertion near `012724` and found no additional complete blue-bag insertion. A brief insertion could fall between the sampled frames. [Candidate source frames](../runs/pocket_detection/pocket_diagnosis/archived_pocket_candidates.jpg)

The Take 4 training split already contains clearly visible blue empty pockets, including `015188` and `015725`, as well as green and pink empty pockets and yellow packaging material. All 254 seated-label training annotations show the green bag in the close-up recording. The 33 blue seated-label examples are all in validation and come from one insertion. Prioritize new examples of the blue bag going from empty to seated in the existing overhead view. [Annotated examples by color and state](../runs/pocket_detection/pocket_diagnosis/bag_colors_and_pocket_states.jpg)

Start with one short recording and check that the full pocket and work area are visible. Collect multiple distinct cycles with that framing for training, validation, and a separate final test. [Take 4 failure analysis](../runs/pocket_detection/pocket_diagnosis/report.md)
