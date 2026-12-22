# Phase 0 audit

## Baseline status

`experiment_01` was training on the RTX 3090 at the audit snapshot. Epoch 32 was complete. The run produced a recent `last.pt`, and its process was still using GPU memory. The following baseline figures use epochs 1–32 and the last ten completed epochs in that snapshot, epochs 23–32.

| Measure | Epoch 6 | Epoch 32 | Mean, epochs 23–32 |
| --- | ---: | ---: | ---: |
| Native validation precision | 0.86400 | 0.81085 | 0.80597 |
| Native validation recall | 0.76675 | 0.77441 | 0.77849 |
| Native validation mAP50 | 0.76427 | 0.66093 | 0.64876 |
| Native validation mAP50–95 | 0.65878 | 0.58789 | 0.58226 |
| Fixed micro precision at 0.25 | 0.64848 | 0.63897 | 0.63585 |
| Fixed micro recall at 0.25 | 0.64792 | 0.59862 | 0.60459 |

Epoch 6 led on both native mAP measures through epoch 32. Reported training loss components summed to 3.61944 at epoch 1, 1.12960 at epoch 6, and 0.68209 at epoch 32. The CSV shows mAP moving more than native recall. Establishing the contribution of confidence ranking versus changes in detections would require comparing predictions across checkpoints. Validation covers correlated time blocks from one recording. [Baseline CSV](../runs/experiment_01/results.csv)

## TensorBoard and CSV

| TensorBoard tag | Source |
| --- | --- |
| `validation/mAP50` | Native `metrics/mAP50(B)` |
| `validation/mAP50-95` | Native `metrics/mAP50-95(B)` |
| `validation/precision` | Custom `detection/precision`, micro-averaged at confidence 0.25 and ProbIoU 0.50 |
| `validation/recall` | Custom `detection/recall`, same operating point |
| `validation/accuracy` | Custom `detection/accuracy`, calculated as `TP / (TP + FP + FN)`, or detection Jaccard |
| `training/loss/{box_loss,cls_loss,l1_loss,angle_loss}` | Native epoch averages from `trainer.label_loss_items(trainer.tloss)` |
| `training/loss/total` | Sum of those native reported loss components |
| `validation/loss/*` | Native `val/*` components, with the total derived by summing them |

The training callback logs at epochs 10, 20, 30, and so on. The separate `completed_epochs` preview reads the CSV and uses the same tag mapping. `results.csv` includes both native `metrics/precision(B)` and `metrics/recall(B)` and custom `detection/precision` and `detection/recall`. [Reporting code](../reporting.py#L21) · [Preview code](../reporting.py#L69) · [Custom metrics](../metrics.py#L56) · [Baseline CSV](../runs/experiment_01/results.csv)

## Precision and recall mismatch

All Ultralytics references below refer to the installed **8.4.217** source (`site-packages/ultralytics/` in the `ranim-yolo` environment).

- **Averaging.** Ultralytics takes the mean of the per-class precision and recall values over classes present in the evaluated set. The project sums TP, FP, and FN across classes before taking the ratios. For example, Inner-sleeves contributes 693 of 1,156 validation targets, so it accounts for 59.9% of micro recall's denominator. Under macro averaging each of the three validation classes has equal weight. References `utils/metrics.py:841–846,955–970` and [metrics.py](../metrics.py#L46).
- **Confidence.** Ultralytics constructs an interpolated curve per class, then chooses **one shared** confidence index that maximizes the smoothed mean F1 curve. The reported per-class values all come from that shared index. The project filters each image's predictions at a fixed confidence of 0.25 before matching. Passing `conf=0.25` to native validation sets a prediction floor, so the reported native P/R can still be selected at a different point on the resulting curves. Native OBB validation with `conf=None` resolves to 0.01 in this version. References `utils/metrics.py:841–894`, `engine/validator.py:144–147`, `models/yolo/detect/val.py:163–185` and [metrics.py](../metrics.py#L30).
- **Two calls to the matcher.** `OBBValidator._process_batch` reads `cls` and `bboxes` from both dictionaries, computes ProbIoU, and returns a boolean TP array. It reads neither `conf` nor additional prediction keys. Passing the three postprocessed keys `conf`, `cls`, and `bboxes` therefore works in 8.4.217. Matching masks wrong classes in a newly allocated overlap tensor and mutates only local matching arrays. Native stats are recorded once by the caller. Confusion-matrix updates and prediction saving also occur in the caller, outside either matching call. The target-scaling operation in `_prepare_batch` runs once on each image's selected targets before matching. References `models/yolo/obb/val.py:74–96,129–143`, `engine/validator.py:395–435` and `models/yolo/detect/val.py:227–288`.
- **Indexing and counts.** The first native column is ProbIoU 0.50 because the validator constructs `torch.linspace(0.5, 0.95, 10)`. The current exact equality lookup works for 0.50. Other decimal thresholds can fail when represented in float32. After selecting one column, the boolean array has shape `[number of kept detections]`, so indexing the predicted class IDs and then using `bincount` counts the matched predictions correctly. The custom target count occurs once per image, including images with zero surviving predictions. References `models/yolo/detect/val.py:54–60,235–268` and [metrics.py](../metrics.py#L22).

The source audit establishes two differences in metric definition and found no defect in the current matching or counting path. The contribution of each difference to this checkpoint's numerical gap still needs a same-confidence, same-averaging comparison. Native mAP and checkpoint selection call the inherited implementation. In 8.4.217 the native fitness weights are `[0, 0, 0, 1]` for precision, recall, mAP50, and mAP50–95. References `utils/metrics.py:973–1018`, `engine/trainer.py:953–971` and [metrics.py](../metrics.py#L56).

## Dataset inventory

Counts below come from the JPEG files and their paired text labels in `data/processed`. A class image count includes each image at most once per class. Images with multiple classes appear in multiple class columns.

| Split | Images | Instances | KSK images / instances | Inner-sleeves images / instances | outer-bag images / instances | Empty labels | Missing labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 6,865 | 12,167 | 1,500 / 1,500 | 3,162 / 5,716 | 2,750 / 4,951 | 0 | 0 |
| Validation | 858 | 1,156 | 188 / 188 | 395 / 693 | 275 / 275 | 0 | 0 |
| Test | 858 | 2,010 | 188 / 188 | 395 / 790 | 561 / 1,032 | 0 | 0 |
| Total | 8,581 | 15,333 | 1,876 / 1,876 | 3,952 / 7,199 | 3,586 / 6,258 | 0 | 0 |

Training has 3,067 images with one box, 2,358 with two, 1,376 with three, and 64 with four. Validation has 560 images with one box and 298 with two. Test has 188 images with one box, 188 with two, and 482 with three. There are zero orphan label files and zero exact duplicate rows. Low counts in augmented training batches are compatible with Mosaic and perspective clipping and filtering, but the displayed counts alone cannot establish which transform removed objects. References `data/augment.py:776–777,1252–1257,2835` and [data_loader.py](../data_loader.py#L93).

### Instances by video section

The cut points are 12,186 and 19,771, with each cut point belonging to the following section.

| Source frames | Train KSK / sleeve / bag | Validation KSK / sleeve / bag | Test KSK / sleeve / bag | Total boxes |
| --- | ---: | ---: | ---: | ---: |
| 0–12,185 | 0 / 5,716 / 547 | 0 / 693 / 0 | 0 / 790 / 286 | 8,032 |
| 12,186–19,770 | 0 / 0 / 4,404 | 0 / 0 / 275 | 0 / 0 / 746 | 5,425 |
| 19,771 onward | 1,500 / 0 / 0 | 188 / 0 / 0 | 188 / 0 / 0 | 1,876 |

Validation outer-bag examples come entirely from section 2, while 833 outer-bag instances occur in section 1 across train and test. This matters when interpreting weaker outer-bag results. [Split boundaries](../config.py#L11) · [Chronological split implementation](../data_loader.py#L61)

### Oriented box dimensions

Width below means the longer box edge, and height the shorter edge. I denormalized each label using its prepared image dimensions and averaged opposite edge lengths. Padding translates the corners without changing their pixel lengths, so these lengths also describe the box at the original video scale. For the 640 estimates I multiplied by `640 / max(padded_width, padded_height)`, the isotropic resize before integer rounding and letterbox padding. These are pre-augmentation sizes in pixels for all three splits. References `data/base.py:350–358` and [data_loader.py](../data_loader.py#L93).

| Class | Native width p10 / p50 / p90 | Native height p10 / p50 / p90 | At 640 width p10 / p50 / p90 | At 640 height p10 / p50 / p90 |
| --- | ---: | ---: | ---: | ---: |
| KSK | 1093.9 / 1447.4 / 1623.6 | 749.6 / 967.5 / 1009.1 | 364.6 / 482.5 / 541.2 | 249.9 / 322.5 / 336.4 |
| Inner-sleeves | 337.4 / 819.6 / 1059.2 | 144.6 / 232.3 / 521.7 | 111.0 / 270.4 / 353.1 | 48.2 / 77.4 / 173.9 |
| outer-bag | 452.5 / 616.3 / 1217.3 | 363.7 / 457.2 / 986.2 | 148.1 / 205.3 / 405.6 | 121.2 / 152.4 / 326.8 |

The smallest short edges at 640 are 92.1 px for KSK, 40.3 px for Inner-sleeves, and 121.2 px for outer-bag. The **training-only** 640 area terciles are **18,724.2** and **49,140.7 px²**. Those cutoffs can be frozen for later validation and test recall breakdowns without deriving cutoffs from either held-out split.

## Recorded configuration

- `args.yaml` records `yolo26n-obb.pt`, the prepared data YAML, GPU 0, 640 pixels, batch 8, 50 epochs, four workers, AMP enabled, seed 0, and validation enabled. It agrees with the supplied baseline settings and the explicit arguments passed by the project. [Run arguments](../runs/experiment_01/args.yaml#L1) · [Training call](../train.py#L35)
- The YAML records `optimizer: auto` and the unresolved defaults `lr0: 0.01`, `momentum: 0.937`, and `warmup_bias_lr: 0.1`. The installed auto branch chooses AdamW with LR 0.001429 for this three-class run and uses 0.9 momentum and zero bias warmup LR on that branch. The YAML also records `lrf: 0.01`, `cos_lr: false`, `patience: 100`, `weight_decay: 0.0005`, `warmup_epochs: 3.0`, and `close_mosaic: 10`. Reference `engine/trainer.py:1232–1241`. [Optimizer arguments](../runs/experiment_01/args.yaml#L75)
- The augmentation arguments match the supplied values. They include `mosaic: 1.0`, `scale: 0.5`, `fliplr: 0.5`, and HSV `0.015 / 0.7 / 0.4`. The serialized `randaugment` and `erasing: 0.4` values are present, while the OBB dataset uses the detection transform builder. Those two options are applied by the separate classification transform builder. References `data/dataset.py:343,1332` and `data/augment.py:2835,2970–3067`. [Augmentation arguments](../runs/experiment_01/args.yaml#L96)

## Phase 1 measured reconciliation

The validation-only cross-check captured the epoch-6 best checkpoint and the epoch-40 last checkpoint while training continued. On each checkpoint, with both native candidate confidence floors, the custom micro TP, FP, and FN exactly matched the counts recomputed from native matches at confidence 0.25. The table decomposes native shared-F1 macro P/R minus custom fixed micro P/R for the 0.001 candidate floor. Values are absolute percentage points.

| Checkpoint | Metric | Averaging | Confidence selection | Interpolation | Unexplained |
| --- | --- | ---: | ---: | ---: | ---: |
| Epoch 6 best | Precision | +14.53 | +7.05 | −0.07 | 0.00 |
| Epoch 6 best | Recall | +15.63 | −3.78 | +0.03 | 0.00 |
| Epoch 40 last | Precision | +15.59 | −0.34 | −0.17 | 0.00 |
| Epoch 40 last | Recall | +17.44 | +0.91 | +0.04 | 0.00 |

For example, on the epoch-40 snapshot at 0.25, Inner-sleeves recall was 239/693 and the other two classes each had 100% recall. Giving each class equal weight raises recall from 0.6073 micro to 0.7816 macro at the same threshold. The remaining differences come from the shared native confidence selection and interpolation. The native shared-F1 cutoff in the 0.001 passes was 0.7568 for epoch 6 and 0.0791 for epoch 40. Those native cutoffs describe the cross-check and are independent of deployment threshold selection. [Full breakdown](../runs/experiment_01/metrics_crosscheck.json) · [Cross-check code](../tools/crosscheck_metrics.py)

New TensorBoard tags use `validation/native/{precision,recall}` and `validation/custom/{precision,recall,jaccard}`. New CSVs use `metrics/precision(B)`, `metrics/recall(B)`, `detection/precision`, `detection/recall`, and `detection/jaccard`. Historical CSVs keep their original headers. [Reporting](../reporting.py) · [Metrics](../metrics.py) · [Synthetic tests](../tests/test_metrics.py)

## Phase 3 final baseline validation

`experiment_01` finished all 50 epochs. Its last-10-epoch mean native validation mAP50–95 was **0.6068**. From epoch 6 to epoch 50, reported training loss fell from **1.1296** to **0.2882**, while validation classification loss rose from **1.6480** to **2.4736** and total validation loss rose from **2.6924** to **3.4258**. This is consistent with overfitting to the training blocks. [Baseline CSV](../runs/experiment_01/results.csv)

| Checkpoint | Epoch | Native mAP50 | Native mAP50–95 | KSK AP50–95 | Inner-sleeves AP50–95 | outer-bag AP50–95 | Selected confidence | Micro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best | 6 | 0.7643 | 0.6586 | 0.9948 | 0.4571 | 0.5240 | 0.05 | 0.6580 |
| Last | 50 | 0.6755 | 0.6072 | 0.9929 | 0.3115 | 0.5173 | 0.05 | 0.6225 |

Both checkpoints selected the lower edge of the requested validation sweep. The best checkpoint at 0.05 had 1.000 KSK recall, 0.505 Inner-sleeves recall, and 1.000 outer-bag recall. Outer-bag precision was 0.376. Section 1 accounted for 455 of its 456 outer-bag false positives. Section 2 had 275 outer-bag true positives and zero outer-bag errors at this cutoff. [Best validation report](../runs/experiment_01/eval_val/best/summary.json) · [Last validation report](../runs/experiment_01/eval_val/last/summary.json)

For the best checkpoint, small, medium, and large object recall was 0.981, 0.390, and 0.916 using the frozen training-only size cutoffs. The section and size breakdowns reflect the dataset's scene and class confounding. Validation has no outer-bag positives in section 1. Every image has at least one label, and validation and test use blocks from the same recording. A separate labeled take with mixed-class scenes and some object-free frames would measure behavior that these splits cannot.

