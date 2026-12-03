"""Unit tests for anomaly detection models and checkpoint serialization."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_sample_data import generate_dataset
from vehicle_defect_ad.config import AppConfig
from vehicle_defect_ad.data import build_dataloaders
from vehicle_defect_ad.models import build_detector, load_detector


class TestAnomalyModels(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        generate_dataset(
            output_dir=self.root / "data",
            categories=["cable"],
            n_train_good=6,
            n_test_good=2,
            n_test_per_defect=1,
            image_size=96,
            seed=11,
        )
        self.cfg = AppConfig()
        self.cfg.data.root_dir = str(self.root / "data")
        self.cfg.data.image_size = 64
        self.cfg.data.batch_size = 4
        self.cfg.model.epochs = 2
        self.cfg.model.padim_reduced_dim = 16

        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(
            self.cfg.data.root_dir,
            category="cable",
            image_size=64,
            batch_size=4,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_detectors_fit_predict_save_load(self) -> None:
        batch = next(iter(self.test_loader))
        imgs = batch["image"]
        bsz = imgs.shape[0]

        for model_name in ("convae", "padim", "patchcore", "hybrid"):
            with self.subTest(model=model_name):
                det = build_detector(model_name, self.cfg, device="cpu")
                det.fit(self.train_loader, self.val_loader)
                out = det.predict_batch(imgs)
                self.assertEqual(out.image_scores.shape, (bsz,))
                self.assertEqual(out.anomaly_maps.shape, (bsz, 64, 64))

                ckpt = self.root / f"cable_{model_name}.pt"
                det.save(ckpt)
                loaded = load_detector(ckpt, device="cpu")
                out2 = loaded.predict_batch(imgs)
                self.assertAlmostEqual(
                    float(out.image_scores[0]), float(out2.image_scores[0]), places=4
                )


if __name__ == "__main__":
    unittest.main()
