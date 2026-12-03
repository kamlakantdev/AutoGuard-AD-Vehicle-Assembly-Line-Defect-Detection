"""Integration tests for DefectInspectionPipeline and FastAPI service."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import api as api_module
from scripts.generate_sample_data import generate_dataset
from vehicle_defect_ad.config import AppConfig
from vehicle_defect_ad.data import build_dataloaders
from vehicle_defect_ad.inference import DefectInspectionPipeline
from vehicle_defect_ad.models import build_detector


class TestPipelineAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        data_dir = self.root / "data"
        ckpt_dir = self.root / "checkpoints"
        generate_dataset(
            output_dir=data_dir,
            categories=["cable"],
            n_train_good=6,
            n_test_good=2,
            n_test_per_defect=1,
            image_size=96,
            seed=99,
        )
        cfg = AppConfig()
        cfg.data.root_dir = str(data_dir)
        cfg.data.image_size = 64
        cfg.data.batch_size = 4
        cfg.model.epochs = 2
        cfg.model.padim_reduced_dim = 16

        train_loader, val_loader, _ = build_dataloaders(
            data_dir, category="cable", image_size=64, batch_size=4
        )
        det = build_detector("hybrid", cfg, device="cpu")
        det.fit(train_loader, val_loader)
        det.save(ckpt_dir / "cable_hybrid.pt")

        self.data_dir = data_dir
        self.ckpt_dir = ckpt_dir
        api_module.CHECKPOINTS_DIR = ckpt_dir
        api_module._pipeline = None
        self.client = TestClient(api_module.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pipeline_inspect_file(self) -> None:
        pipeline = DefectInspectionPipeline(checkpoints_dir=self.ckpt_dir)
        sample_img = next((self.data_dir / "cable" / "test" / "missing_wire").glob("*.png"))
        pred = pipeline.inspect_file(sample_img, category="cable", model_name="hybrid")
        payload = pred.to_dict()
        self.assertEqual(payload["category"], "cable")
        self.assertEqual(payload["model_name"], "hybrid")
        self.assertIn(payload["status"], ("PASS", "DEFECTIVE"))

    def test_fastapi_endpoints(self) -> None:
        resp_health = self.client.get("/health")
        self.assertEqual(resp_health.status_code, 200)
        self.assertEqual(resp_health.json()["status"], "ok")

        img = Image.fromarray(np.full((96, 96, 3), 128, dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        b64 = base64.b64encode(raw_bytes).decode("ascii")

        resp_pred = self.client.post(
            "/predict",
            json={
                "image_base64": b64,
                "category": "cable",
                "model_name": "hybrid",
                "include_visuals": True,
            },
        )
        self.assertEqual(resp_pred.status_code, 200)
        data = resp_pred.json()
        self.assertIn("anomaly_score", data)
        self.assertIn("overlay_base64_png", data)

        resp_raw = self.client.post(
            "/predict/raw?category=cable&model_name=hybrid&include_visuals=false",
            content=raw_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(resp_raw.status_code, 200)
        self.assertIn("status", resp_raw.json())


if __name__ == "__main__":
    unittest.main()
