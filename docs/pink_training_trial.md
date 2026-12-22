# Pink-bag fine-tuning trial

V4 starts from V3's `best_pocket.pt` checkpoint and runs six epochs with a new AdamW optimizer and an initial learning rate of 0.0002. It uses the same four classes, 640-pixel input, scale range, rotation, and perspective as V3. The last two epochs close mosaic augmentation. The trial compares the complete fine-tuning recipe with the frozen V3 starting model.

## What happens in each step

1. The data loader retains the 6,926 existing training images and adds 695 pink images from frames `000000`–`000749`. The 300 exported images from `000827`–`001151` are held out in a separate dataset. Frames from `000924` onward cover the second empty-to-seated transition. Neither part of the pink holdout participates in training or checkpoint selection. Both pink sections show the same bag and recording setup.
2. The existing `train.py` script loads the saved V3 weights and fine-tunes one candidate. The original 808-image blue validation set is used after every epoch. `best_pocket.pt` keeps the checkpoint with the best seated-label F1 at 0.25 confidence, using empty-pocket F1 as a tie-breaker. `best.pt` tracks overall validation mAP50–95, and `last.pt` saves the final epoch.
3. The existing evaluator checks the candidate on the original validation set. It evaluates both the frozen V3 and the selected V4 checkpoint at 0.25 confidence on the same pink holdout, with results for the full held-out block and the second reinsertion. The original reserved test split stays reserved. [V4 experiment settings](../experiments/pocket_detection_v4.py)
4. Compare how many real seated labels each model finds, how many false positives it produces, and how the empty-pocket and other classes change. An improvement on this pink holdout shows transfer within the same recording. A different production recording is needed to estimate pink-bag generalization.

## Follow the training

In TensorBoard at `http://localhost:6008`, select `pocket_detection_v4/tensorboard/completed_epochs`, use **Step** on the horizontal axis, and set smoothing to zero. Each point is one completed epoch. This six-epoch trial appears in `completed_epochs` since the regular `training` series logs every ten epochs.

- `training/loss/total` tracks the training objective. `validation/loss/total` tracks the same objective on the blue validation data.
- `validation/pocket_with_label/recall` shows the share of labeled pockets the model finds. Its precision curve shows the share of detections that are correct.
- These curves describe the blue validation set. Pink performance comes from the final holdout comparison after the checkpoint is selected.

To reproduce the run from the project root, set `ACTIVE_EXPERIMENT` to `"pocket_detection_v4"` in `config.py` and choose a fresh run name if this run already exists. Prepare the dataset once with `python data_loader.py`. Run `python train.py`, `python tools/evaluate.py`, and `python tools/compare_runs.py` in that order. The completed V4 job used this preset. The default experiment remains V3 for the normal video review.

## What happened in this trial

Training and evaluation finished. The selected V4 pocket checkpoint came from epoch 4. On the held-out second pink reinsertion at 0.25 confidence, seated-label detections improved from 57 of 105 to 105 of 105, with false positives rising from zero to five. Empty-pocket detections improved from 92 of 97 to 97 of 97 and false positives fell from 18 to seven. On the original blue validation set, both checkpoints found all 33 seated labels. V4 found 55 of 136 empty pockets, up from 14 of 136. [Full comparison](../runs/pocket_detection_v4/comparison.md)

In frame `001044`, V4 predicted an empty pocket and a seated label on the same pocket while the operator was still inserting the card. This example shows why transition frames matter when interpreting the higher seated-label recall. [Frame 001044](../runs/pocket_detection_v4/eval_pink/candidate/qa_images/02_frame_001044.jpg)

On the blue TensorBoard curves, compare epochs 4 and 6. Training loss moved from 0.745 to 0.459 and validation loss rose from 1.254 to 1.468. Blue seated-label recall fell from 100% to 54.5%. Mosaic augmentation ended after epoch 4, so the later training batches use a different mix of augmentations. The validation recall drop shows why epoch 4 was retained as the pocket checkpoint.
