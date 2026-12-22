

Uploading demo (1).mp4…



https://github.com/user-attachments/assets/28327520-6e92-42fb-84b9-379a273b4622



# KSK Packaging Control & Traceability

A vision-based industrial Poka-Yoke prototype that combines YOLO object detection and a finite-state machine to manage packaging-related barcode scan authorization.

**Status: Work in progress — offline prototype, not a deployed industrial interlock.**

## Process Demonstration

![Packaging Control Demonstration](demo/packaging.gif)



## Problem

Operators can register wiring harnesses (KSKs) as packaged before completing the physical work. Premature or multiple scans may generate labels that accumulate separately from their products, increasing the risk of a bag label being placed on the wrong harness. An additional manual check is used to contain this risk.

The objective is to keep each scanned harness, packaging cycle and printed label associated, while reducing the opportunity for premature scans and label accumulation.

## Solution

An overhead camera observes the packaging table. A custom YOLO oriented bounding box (OBB) detector identifies harnesses, packaging materials and label-pocket states. Temporal evidence is passed to a deterministic controller that evaluates barcode and printer events.

```mermaid
flowchart LR
    C[Camera or recorded video] --> Y[YOLO OBB detector]
    Y --> E[Temporal evidence]
    E --> F[Finite-state controller]
    S[Barcode and print events] --> F
    F --> A[Allow or block scan / hold]
    F --> L[Decision log]
```

The detector is learned from annotated examples; the controller follows explicit Python rules. Equipment events are replayed from CSV files in the current prototype. Physical scanner enforcement is a future integration.

## State machine

```mermaid
stateDiagram-v2
    [*] --> WaitHarness
    WaitHarness --> Ready: Harness evidence
    Ready --> WaitHarness: Bench clear
    Ready --> WaitPrint: Accept harness scan 1
    WaitPrint --> Verify: Matching print confirmation
    Verify --> Packing: Matching label and harness scans 2 and 3
    Packing --> WaitClear: Seated label evidence
    WaitClear --> WaitHarness: Bench clear
    WaitPrint --> Hold: Timeout or premature removal
    Verify --> Hold: Removal or repeated wrong barcodes
    Packing --> Hold: Removal without label
    Hold --> WaitHarness: Simulated supervisor abort
```

| State | Scanner authorization |
| --- | --- |
| Waiting for harness | Locked |
| Ready for harness scan | Open |
| Waiting for print confirmation | Locked |
| Verify label and harness | Open for expected barcodes |
| Waiting for seated label | Locked |
| Waiting for workstation to clear | Locked |
| Hold | Locked |

The implementation also handles cancellation and simulated supervisor recovery. **Current limitation:** the initial scan is authorized on harness or packaging-material presence, not verified packaging readiness. A premature first scan is therefore still possible.

## Value added

| Existing risk | Prototype designed to prevent | Evidence so far |
| --- | --- | --- |
| Multiple labels from repeated scans | Lock the cycle after scan 1 | Tested in replay |
| Premature scanning | Authorize only when physically ready | Readiness detection still incomplete |
| Wrong or repeated verification scans | Check expected harness and label identifiers | Tested in replay |
| Missing label | Require seated-label evidence before reset | Tested in replay; visual errors remain possible |
| Incomplete cycle / early removal | Hold the next cycle | Tested in replay |

These are design objectives and offline test observations, not measured production savings or guarantees.

## Model development and results

The detection pipeline uses CVAT OBB annotations, Ultralytics YOLO26, chronological frame-block splits, and custom evaluation scripts. The model has evolved through several experiments:

| Version | Approach |
| --- | --- |
| V1 | Initial four-class pocket detector |
| V2 | Added packaging footage |
| V3 | Wider zoom and viewpoint augmentation |
| V4 | Fine-tuned on a different packaging color |
| V5 | Separate sleeve and outer-bag classes, stronger hue augmentation |

V3 uses KSK, packaging material, empty pocket and pocket with label. V5 uses five classes; evaluation and controller integration remain pending.

### V3 results reported in the original project records

Dataset: 6,926 training images, 808 validation images and 808 test images. These are video-derived frames; splits use chronological blocks rather than independent production sites.

Validation results for the selected pocket checkpoint (epoch 16, confidence 0.25):

| Class | Matched / labeled | Precision* | Recall* | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| KSK | 188 / 188 | 99.5% | 100.0% | 98.7% |
| Packaging material | 936 / 940 | 84.9% | 99.6% | 80.6% |
| Empty pocket | 14 / 136 | 100.0% | 10.3% | 44.0% |
| Pocket with label | 33 / 33 | 84.6% | 100.0% | 83.7% |

*Precision and recall calculated from the reported matched, false-positive and labeled instance counts. AP measures detection performance over confidence and localization criteria; it is not the percentage of successful packaging cycles.*

Reported test mAP50: **98.3%**; mAP50–95: **76.9%**. The test split contains no seated-label examples, so that class is not independently evaluated by those test scores.


## My role

I defined the industrial problem, mapped the packaging process, prepared and annotated video data using CVAT, trained and evaluated detection models, experimented with model settings, and tested the decision-making prototype. AI assistance was used to develop, review and document the Python implementation.

## Data and confidentiality

Production videos, annotated images, barcode records, model weights and generated training outputs are not included. Only synthetic demonstration material is provided. Review all source and documentation for company approval before making the repository public.
