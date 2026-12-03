"""Unit tests for evaluation metrics (ROC-AUC, F1, PRO-Score)."""

from __future__ import annotations

import unittest

import numpy as np

from vehicle_defect_ad.evaluation import compute_pro_score, evaluate_predictions


class TestMetrics(unittest.TestCase):
    def test_perfect_separation_metrics(self) -> None:
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.85, 0.95])

        gt_masks = np.zeros((4, 32, 32), dtype=np.float32)
        gt_masks[2, 8:16, 8:16] = 1.0
        gt_masks[3, 18:26, 18:26] = 1.0

        amaps = np.zeros((4, 32, 32), dtype=np.float32) + 0.05
        amaps[2, 8:16, 8:16] = 0.95
        amaps[3, 18:26, 18:26] = 0.95

        res = evaluate_predictions(
            image_labels=labels,
            image_scores=scores,
            gt_masks=gt_masks,
            anomaly_maps=amaps,
            defect_types=["good", "good", "bent_wire", "poke_insulation"],
            calibrated_threshold=0.5,
        )
        self.assertEqual(res["image_auroc"], 1.0)
        self.assertEqual(res["pixel_auroc"], 1.0)
        self.assertEqual(res["image_opt_f1"], 1.0)
        self.assertGreater(res["pro_score"], 0.9)
        self.assertIn("bent_wire", res["per_defect"])

    def test_pro_score_empty_masks(self) -> None:
        gt = np.zeros((2, 16, 16), dtype=np.float32)
        amap = np.ones((2, 16, 16), dtype=np.float32)
        self.assertEqual(compute_pro_score(gt, amap), 0.0)


if __name__ == "__main__":
    unittest.main()
