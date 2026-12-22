import unittest

import numpy as np
import torch
from ultralytics.models.yolo.obb import OBBValidator

from metrics import DetectionValidator, detection_scores, iou_column


class DetectionMetricsTest(unittest.TestCase):
    def test_scores(self):
        scores = detection_scores(2, 1, 3)
        self.assertAlmostEqual(scores["precision"], 2 / 3)
        self.assertAlmostEqual(scores["recall"], 2 / 5)
        self.assertAlmostEqual(scores["jaccard"], 2 / 6)
        self.assertEqual(detection_scores(0, 0, 0)["jaccard"], 0)

    def test_iou_column_handles_float32(self):
        thresholds = torch.linspace(0.50, 0.95, 10).tolist()
        self.assertEqual(iou_column(thresholds, 0.55), 1)
        with self.assertRaisesRegex(ValueError, "Available"):
            iou_column(thresholds, 0.53)

    def test_rotated_matching_ignores_low_confidence_and_duplicate_claims(self):
        validator = DetectionValidator.__new__(DetectionValidator)
        validator.nc, validator.niou, validator.match_column = 2, 10, 0
        validator.iouv = torch.linspace(0.50, 0.95, 10)
        validator.names = {0: "KSK", 1: "Inner-sleeves"}
        validator.targets = np.zeros(2, dtype=int)
        validator.predictions = np.zeros(2, dtype=int)
        validator.correct = np.zeros(2, dtype=int)
        a, b = [40, 40, 32, 15, 0.3], [160, 90, 32, 15, 0.4]
        predictions = {
            "cls": torch.tensor([0, 0, 0, 1]),
            "conf": torch.tensor([0.9, 0.8, 0.7, 0.2]),
            "bboxes": torch.tensor([a, a, b, b]),
        }
        targets = {"cls": torch.tensor([0, 1]), "bboxes": torch.tensor([a, b])}
        originals = {key: value.clone() for key, value in targets.items()}
        expected = OBBValidator._process_batch(validator, predictions, targets)["tp"]
        actual = validator._process_batch(predictions, targets)["tp"]
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(all(torch.equal(targets[key], originals[key]) for key in originals))
        overall, by_class = validator.threshold_scores()
        self.assertEqual(overall, detection_scores(1, 2, 1))
        self.assertEqual(by_class["Inner-sleeves"], detection_scores(0, 0, 1))


if __name__ == "__main__":
    unittest.main()
