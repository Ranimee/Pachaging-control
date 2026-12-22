# KSK Packaging Control & Traceability

A vision-based industrial Poka-Yoke prototype that combines YOLO object detection and a finite-state machine to manage packaging-related barcode scan authorization.

**Status: Work in progress — offline prototype, not a deployed industrial interlock.**

## Demo

![Synthetic replay of scanner authorization, a rejected scan, barcode verification and a premature-removal hold](demo/controller_demo.gif)

This animation was generated from the actual controller's output using synthetic barcode events and synthetic camera evidence. It does not contain factory footage, and no physical scanner or printer is being controlled.

Run the same checks yourself:

```bash
python demo/run_demo.py
```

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

**Failure example:** V3 matched only 14 of 136 empty-pocket annotations at the stated confidence. The recorded replay also admits an early scan before sleeves are finished. These are important gaps in the current design, even when overall mAP is high.

The project documentation reports a 5-minute-22-second video replay of two packaging cycles and five simulated scenarios. The included 14-step synthetic demo was independently run successfully against the supplied controller. Original weights, videos, and per-frame predictions are not distributed, so historical training metrics and full video replay cannot be independently reproduced from this repository alone.

## How to run

### Quick start (no model or hardware required)

Python 3.10 or later is sufficient for the synthetic controller demo:

```bash
python demo/run_demo.py
```

The console shows OPEN / LOCKED decisions, state transitions, rejection of mismatched barcodes and a hold after premature removal. Run from the repository root.

### Detector development and historical replay

The full training pipeline was developed in a 64-bit Python 3.11 environment with PyTorch and an NVIDIA GPU. Install the appropriate PyTorch build for your system from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the remaining dependencies.

```bash
pip install -r requirements.txt
```

Configure your own authorized data, weights and paths in `config.py` and `experiments/`. The historical scripts expect private datasets in `data/` and checkpoints/evaluation reports in `runs/`. Once supplied:

```bash
python train.py
python tools/evaluate.py
python test.py
python shadow_test.py
python -m unittest discover tests
```

For video inference set `TEST_VIDEO`; for live detection set `LIVE_SOURCE`. The replay script requires matching per-frame predictions and recorded event timings; overlay rendering also needs FFmpeg. Some dataset-cache and monitoring routines are Linux-specific. This training repository is not a drop-in 32-bit Windows/ONNX application.

## Repository structure

```text
config.py               Shared settings
data_loader.py          CVAT dataset preparation
train.py                YOLO training
test.py                 Detection / video review
evidence.py             Temporal evidence
package_controller.py   Main state machine
equipment.py            Recorded equipment interface
shadow_test.py          Offline replay
sequence_controller.py  Legacy controller
metrics.py              Evaluation metrics
reporting.py            Training logs and checkpoints
experiments/            Model configurations
tools/                  Evaluation and dataset utilities
tests/                  Tests and simulated event fixtures
docs/                   Design and experimental documentation
demo/                   Runnable synthetic demo and animation
```

The existing module layout is deliberately preserved to avoid breaking imports and experiment paths.

## Development status and limitations

- [x] CVAT annotation and custom YOLO OBB training
- [x] Detector evaluation and recorded video review pipeline
- [x] State machine and offline equipment-event replay
- [x] Hardware-free synthetic demonstration
- [ ] Validate ready-to-scan evidence across different products and colors
- [ ] Prevent stale label evidence from carrying across phases
- [ ] Integrate and evaluate the latest five-class detector in the controller
- [ ] Implement rework and fault-recovery rules
- [ ] Connect physical barcode scanner and printer interfaces
- [ ] Validate cycle-level false authorizations, missed authorizations and latency
- [ ] Industrial pilot with existing manual verification retained

The current system does not guarantee physical identity continuity, actual bag closure or scanner blocking. The goal is to evaluate integration without modifying the existing production management software. Any production changes or removal of manual checks require separate approval and validation.

## My role

I defined the industrial problem, mapped the packaging process, prepared and annotated video data using CVAT, trained and evaluated detection models, experimented with model settings, and tested the decision-making prototype. AI assistance was used to develop, review and document the Python implementation.

## Data and confidentiality

Production videos, annotated images, barcode records, model weights and generated training outputs are not included. Only synthetic demonstration material is provided. Review all source and documentation for company approval before making the repository public.
