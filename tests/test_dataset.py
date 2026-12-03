"""Unit tests for MVTec AD dataset loading and synthetic data generator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_sample_data import generate_dataset
from vehicle_defect_ad.data import (
    MVTecADDataset,
    build_dataloaders,
    discover_mvtec_samples,
    summarize_category,
)


class TestMVTecDataset(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        generate_dataset(
            output_dir=self.root,
            categories=["cable", "screw"],
            n_train_good=6,
            n_test_good=3,
            n_test_per_defect=2,
            image_size=128,
            seed=7,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_discovery_and_summary(self) -> None:
        summary = summarize_category(self.root, "cable")
        self.assertEqual(summary["train_good"], 6)
        self.assertEqual(summary["test_good"], 3)
        self.assertEqual(summary["test_defect"], 10)  # 5 defect types * 2

        test_samples = discover_mvtec_samples(self.root, "cable", "test")
        for s in test_samples:
            if s.label == 1:
                self.assertIsNotNone(s.mask_path)
                self.assertTrue(s.mask_path.exists())
            else:
                self.assertIsNone(s.mask_path)

    def test_dataset_tensor_shapes(self) -> None:
        ds = MVTecADDataset(self.root, category="screw", split="test", image_size=96)
        item = ds[0]
        self.assertEqual(tuple(item["image"].shape), (3, 96, 96))
        self.assertEqual(tuple(item["mask"].shape), (1, 96, 96))
        self.assertIn(int(item["label"].item()), (0, 1))

    def test_dataloaders_split(self) -> None:
        train_loader, val_loader, test_loader = build_dataloaders(
            self.root, category="cable", image_size=64, batch_size=4, val_split=0.25
        )
        self.assertGreater(len(train_loader.dataset), 0)
        self.assertGreater(len(val_loader.dataset), 0)
        self.assertEqual(len(test_loader.dataset), 13)


if __name__ == "__main__":
    unittest.main()
