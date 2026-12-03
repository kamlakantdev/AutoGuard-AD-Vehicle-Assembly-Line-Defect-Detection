"""Production inference pipeline with defect bounding boxes and confidence scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import find_objects, label as connected_components

from vehicle_defect_ad.data.transforms import preprocess_image
from vehicle_defect_ad.models import BaseAnomalyDetector, load_detector
from vehicle_defect_ad.utils.visualization import render_heatmap_overlay


@dataclass
class InspectionPrediction:
    """Structured assembly-line QA inspection result for one part image."""

    category: str
    model_name: str
    is_defective: bool
    anomaly_score: float
    threshold: float
    confidence: float
    defect_area_ratio: float
    bounding_boxes: list[dict[str, int]]
    anomaly_map: np.ndarray
    heatmap_rgb: np.ndarray
    overlay_rgb: np.ndarray
    binary_mask: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "model_name": self.model_name,
            "status": "DEFECTIVE" if self.is_defective else "PASS",
            "is_defective": self.is_defective,
            "anomaly_score": round(self.anomaly_score, 4),
            "threshold": round(self.threshold, 4),
            "confidence": round(self.confidence, 4),
            "defect_area_ratio": round(self.defect_area_ratio, 4),
            "num_defect_regions": len(self.bounding_boxes),
            "bounding_boxes": self.bounding_boxes,
        }


class DefectInspectionPipeline:
    """Loads category checkpoints and executes end-to-end part inspection."""

    def __init__(
        self,
        checkpoints_dir: str | Path = "artifacts/checkpoints",
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.device = torch.device(device)
        self._cache: dict[tuple[str, str], BaseAnomalyDetector] = {}

    def available_models(self) -> list[dict[str, str]]:
        if not self.checkpoints_dir.exists():
            return []
        found = []
        for path in sorted(self.checkpoints_dir.glob("*.pt")):
            stem = path.stem
            if "_" in stem:
                parts = stem.rsplit("_", 1)
                found.append({"category": parts[0], "model": parts[1], "path": str(path)})
        return found

    def get_detector(self, category: str, model_name: str = "hybrid") -> BaseAnomalyDetector:
        key = (category, model_name)
        if key not in self._cache:
            ckpt = self.checkpoints_dir / f"{category}_{model_name}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {ckpt}. Train models first via scripts/train.py."
                )
            self._cache[key] = load_detector(ckpt, device=self.device)
        return self._cache[key]

    def inspect_rgb(
        self,
        image_rgb: np.ndarray,
        category: str,
        model_name: str = "hybrid",
        threshold_override: float | None = None,
    ) -> InspectionPrediction:
        detector = self.get_detector(category, model_name)
        tensor = preprocess_image(image_rgb, image_size=detector.image_size).unsqueeze(0)
        out = detector.predict_batch(tensor)

        score = float(out.image_scores[0])
        amap = out.anomaly_maps[0]
        threshold = float(threshold_override if threshold_override is not None else detector.threshold)
        is_defective = score >= threshold

        scale = max(detector.score_std, 0.25)
        margin = (score - threshold) / scale
        prob_defect = float(1.0 / (1.0 + np.exp(-margin)))
        confidence = prob_defect if is_defective else (1.0 - prob_defect)

        pix_thresh = detector.map_mean + 2.5 * max(detector.map_std, 1e-4)
        norm_high = max(float(np.max(amap)), detector.map_mean + 10.0 * max(detector.map_std, 0.5))
        heatmap_rgb, overlay_rgb, binary_mask = render_heatmap_overlay(
            image_rgb,
            amap,
            threshold=pix_thresh,
            norm_low=max(0.0, detector.map_mean),
            norm_high=norm_high,
        )

        boxes: list[dict[str, int]] = []
        if is_defective and (binary_mask > 0).any():
            labeled, _ = connected_components(binary_mask > 0)
            slices = find_objects(labeled)
            min_area = max(12, int(image_rgb.shape[0] * image_rgb.shape[1] * 0.001))
            for sl in slices:
                if sl is None:
                    continue
                y0, y1 = int(sl[0].start), int(sl[0].stop)
                x0, x1 = int(sl[1].start), int(sl[1].stop)
                w, h = x1 - x0, y1 - y0
                if w * h >= min_area:
                    boxes.append({"x": x0, "y": y0, "width": w, "height": h})

        defect_area_ratio = float((binary_mask > 0).mean()) if is_defective else 0.0

        return InspectionPrediction(
            category=category,
            model_name=model_name,
            is_defective=is_defective,
            anomaly_score=score,
            threshold=threshold,
            confidence=confidence,
            defect_area_ratio=defect_area_ratio,
            bounding_boxes=boxes,
            anomaly_map=amap,
            heatmap_rgb=heatmap_rgb,
            overlay_rgb=overlay_rgb,
            binary_mask=binary_mask,
        )

    def inspect_file(
        self,
        image_path: str | Path,
        category: str,
        model_name: str = "hybrid",
        threshold_override: float | None = None,
    ) -> InspectionPrediction:
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return self.inspect_rgb(
            rgb, category=category, model_name=model_name, threshold_override=threshold_override
        )
