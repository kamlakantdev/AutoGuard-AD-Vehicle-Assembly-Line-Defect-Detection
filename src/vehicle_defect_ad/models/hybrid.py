"""Calibrated Hybrid Ensemble combining ConvAE, PaDiM, and PatchCore."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from vehicle_defect_ad.models.base import (
    AnomalyBatchOutput,
    BaseAnomalyDetector,
)
from vehicle_defect_ad.models.convae import ConvAEAnomalyDetector
from vehicle_defect_ad.models.padim import PaDiMAnomalyDetector
from vehicle_defect_ad.models.patchcore import PatchCoreAnomalyDetector


class HybridAnomalyDetector(BaseAnomalyDetector):
    """Z-score calibrated fusion of reconstruction (ConvAE) and feature-space (PaDiM, PatchCore) detectors."""

    model_name = "hybrid"

    def __init__(
        self,
        image_size: int = 128,
        weights: dict[str, float] | None = None,
        convae_kwargs: dict[str, Any] | None = None,
        padim_kwargs: dict[str, Any] | None = None,
        patchcore_kwargs: dict[str, Any] | None = None,
        sigma: float = 2.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(image_size=image_size, sigma=sigma)
        raw_w = weights or {"convae": 0.35, "padim": 0.30, "patchcore": 0.35}
        total_w = max(sum(raw_w.values()), 1e-8)
        self.weights = {k: float(v) / total_w for k, v in raw_w.items()}
        self.device = torch.device(device)

        self.detectors: dict[str, BaseAnomalyDetector] = {
            "convae": ConvAEAnomalyDetector(
                image_size=image_size, sigma=sigma, device=device, **(convae_kwargs or {})
            ),
            "padim": PaDiMAnomalyDetector(
                image_size=image_size, sigma=sigma, device=device, **(padim_kwargs or {})
            ),
            "patchcore": PatchCoreAnomalyDetector(
                image_size=image_size, sigma=sigma, device=device, **(patchcore_kwargs or {})
            ),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        cal_loader = val_loader if val_loader is not None else train_loader
        for name, det in self.detectors.items():
            if self.weights.get(name, 0.0) <= 0.0:
                continue
            stats[name] = det.fit(train_loader, cal_loader)

        self.calibrate(cal_loader)
        return stats

    def predict_batch(self, images: torch.Tensor) -> AnomalyBatchOutput:
        fused_scores = np.zeros(images.shape[0], dtype=np.float32)
        fused_maps = np.zeros(
            (images.shape[0], self.image_size, self.image_size), dtype=np.float32
        )
        reconstructions: np.ndarray | None = None

        for name, det in self.detectors.items():
            w = self.weights.get(name, 0.0)
            if w <= 0.0:
                continue
            out = det.predict_batch(images)
            norm_scores = (out.image_scores - det.score_mean) / max(det.score_std, 1e-6)
            norm_maps = (out.anomaly_maps - det.map_mean) / max(det.map_std, 1e-6)
            fused_scores += w * norm_scores
            fused_maps += w * norm_maps
            if name == "convae":
                reconstructions = out.reconstructions

        # Shift fused map so minimum normal baseline stays near zero
        fused_maps = np.maximum(fused_maps, 0.0)
        return AnomalyBatchOutput(
            image_scores=fused_scores,
            anomaly_maps=fused_maps,
            reconstructions=reconstructions,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "image_size": self.image_size,
            "sigma": self.sigma,
            "weights": self.weights,
            "threshold": self.threshold,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "map_mean": self.map_mean,
            "map_std": self.map_std,
            "sub_states": {k: d.state_dict() for k, d in self.detectors.items()},
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: str | torch.device = "cpu"
    ) -> "HybridAnomalyDetector":
        det = cls(
            image_size=state["image_size"],
            weights=state["weights"],
            sigma=state["sigma"],
            device=device,
        )
        sub_classes: dict[str, type[BaseAnomalyDetector]] = {
            "convae": ConvAEAnomalyDetector,
            "padim": PaDiMAnomalyDetector,
            "patchcore": PatchCoreAnomalyDetector,
        }
        for name, sub_state in state["sub_states"].items():
            det.detectors[name] = sub_classes[name].from_state_dict(sub_state, device=device)

        det.threshold = float(state["threshold"])
        det.score_mean = float(state["score_mean"])
        det.score_std = float(state["score_std"])
        det.map_mean = float(state["map_mean"])
        det.map_std = float(state["map_std"])
        return det
