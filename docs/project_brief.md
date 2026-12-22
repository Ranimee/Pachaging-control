# Project brief

The original brief for this project, written before the scanner controller was built. The current design is in [packaging_control.md](packaging_control.md).

I’m building an AI-based KSK packaging control and traceability system for a LEONI workstation. Please review my current annotated process video and help me design and validate the sequence controller.

## PROJECT GOAL

A KSK is the wiring harness being packed. Operators can currently scan harnesses before physically finishing the packaging. LEPS can then register them as packed, and printed labels can be mixed up or put in the wrong outer-bag pocket. I want a camera, one object detection model, and a state machine to enforce one active harness and one printed label at a time. The scanner should be blocked by default and enabled only for the next permitted scan.

## REQUIRED WORKSTATION SEQUENCE

1. The operator fits all required inner sleeves to the active harness and secures any closures required by the work instruction for that harness. Only then should the first scan be enabled. The harness may already be resting on an open outer bag at this point.
2. Scan 1 reads the harness barcode. Store that ID for the current cycle, request exactly one corresponding print job, and block scanning while waiting for confirmation of the expected label.
3. Scan 2 reads the printed bag label. Accept it only if it matches the label issued for the active harness and print job.
4. Scan 3 reads the harness again. Accept it only if its ID matches scan 1. Block further scans for this cycle.
5. The operator finishes packing the verified harness in the outer bag and seats the verified label inside the transparent pocket. Complete the cycle only after confirming the packing steps, package removal and a clear workstation. The next harness must satisfy its own sleeve readiness check before its first scan.

The limit is three accepted scans per package. Wrong, duplicate and out-of-order reads must never advance the state or trigger another print job. Explain how to block the scanner trigger if the station interface supports it and how to reject unauthorized reads before they reach the printer or LEPS if only software gating is available. Treat the exact scanner, printer, and LEPS interfaces as open questions. Also account for how to keep the verified label associated with the active package from scan 2 through insertion. A camera prediction of a label inside a pocket gives evidence of placement. Barcode events supply identity.

## WHAT THE MODEL AND ANNOTATED VIDEO SHOW

I use one overhead camera and one Ultralytics YOLO oriented bounding box model. The four classes are KSK, packaging_material, pocket_empty, and pocket_with_label. The packaging_material class covers both the inner sleeves and outer bags. Inner sleeves may be any color, and outer bags can vary in shape. Some wires and connectors remain exposed by design. Readiness depends on the required sections of the active harness being sleeved and any required closures being secured.

The attached annotated video is about 5 minutes 22 seconds, 1920 by 1080, and contains two packaging cycles. The overlay shows predictions from the V3 epoch-16 checkpoint. The source recording was kept out of training. The boxes and confidence scores are model outputs. I also reviewed the original footage and saved manually marked event windows with zero-based source frames. The video shows handling, scanner aiming, printing activity, and label insertion. It does not give the decoded barcode values, acceptance status, or print-job IDs.

Cycle 1
- 00:50.162, frame 001500. An inner sleeve is visibly open while the harness is being arranged.
- 01:44.931–01:46.099, frames 003138–003173. Operators handle the blue sleeve near its opening and then move on to gathering the harness. This is a candidate transition window. The operator or work instruction needs to confirm the exact action that completes fitting.
- Around 02:01, the harness is on the open outer bag. At 02:05.060, frame 003740, the scanner light is visible near the harness. Wrapping and insertion follow later.

Cycle 2
- 04:00.760, frame 007200. An inner sleeve is visibly open while the harness is being handled.
- 04:45.737, frame 008545. The scanner is aimed toward the harness. The video cannot confirm that a read was accepted.
- 04:48.377–04:49.449, frames 008624–008656. The near end of the blue sleeve is adjusted, then the sleeved branch is lifted. This may be a required fitting step or simple repositioning. Until the operator confirms which it is, keep this interval marked as uncertain. If it was required fitting and the earlier scanner action produced an accepted read, that would be a premature scan.
- Around 04:58, the scanner is near the printed label. Around 05:00, it returns near the harness. Outer bag wrapping, pocket insertion, and removal follow.

The detector can report packaging material while a sleeve is still open or the harness is occluded. It has also predicted pocket_with_label while the card was outside the pocket. In a small manual held-out sample from this recording, both V3 and V4 detected 2 of 4 clearly seated reference frames. Both detected some seated frames in each cycle. This is a frame-presence check from two insertion events, so it gives limited evidence about reliability in production. I have an offline three-scan controller replay that passed 34 decisions across two simulated cycles. Readiness, barcode reads, print events, and final packing confirmation in that replay were simulated. It has yet to be exercised against synchronized real scanner and print-job logs.

## WHAT I WANT YOU TO DO

1. Review the video and the marked frames. Tell me which parts of each cycle are visually verifiable, which are ambiguous, and which require equipment logs or the operator’s confirmation. In particular, identify the earliest defensible scan-1 readiness point or say what evidence is missing. Treat the two suggested windows as candidates.
2. Propose a simple state machine. For each state, list the required evidence, scanner permission, what a matching scan does, what a wrong or duplicate read does, and how the station recovers after a missed detection, timeout, cancellation, or attempted early removal. Keep one active package until it is verified and removed. Explain how the state machine can hold when the camera signal is uncertain.
3. Tell me whether the four existing classes can provide sufficient visual evidence for each step. I want to keep one model. If more labels are necessary, specify the minimum event timestamps, regions, or visual states to label and show how to define a positive, negative, and ambiguous example. Use existing footage first. Specify exactly what a new recording should show if the final required sleeve fitting is hidden or cannot be distinguished from repositioning.
4. Describe a shadow-mode test using the video and synchronized scanner, printer, and LEPS events. In shadow mode the system records what it would allow or block while the current workstation continues operating. Propose cycle-level measures for premature accepts, missed or delayed valid scans, duplicates, wrong-label cases, false completed-package confirmations, and correct cycles held. Explain what the existing two cycles can establish and what needs additional real cycles.

If you suggest implementation, keep the existing GitHub-style Python project structure. Use in-script configuration, separate modules for detection, state-machine logic, and I/O, and an offline replay before any live control. There is already a sequence_controller.py. Build on it where appropriate.
