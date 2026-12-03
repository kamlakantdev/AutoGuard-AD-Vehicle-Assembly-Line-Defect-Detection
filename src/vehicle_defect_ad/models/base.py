"""Base interface and data structures for anomaly detection models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader


@dataclass
class AnomalyBatchOutput:
    """Standardized output returned by all anomaly detectors."""

    image_scores: np.ndarray  # shape (B,)
    anomaly_maps: np.ndarray  # shape (B, H, W)
    reconstructions: np.ndarray | None = None  # optional shape (B, C, H, W)


def smooth_anomaly_map(amap: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Apply isotropic 2D Gaussian smoothing to a pixel-level anomaly map."""
    if sigma <= 0:
        return amap
    if amap.ndim == 2:
        return gaussian_filter(amap, sigma=sigma).astype(np.float32)
    if amap.ndim == 3:
        return np.stack(
            [gaussian_filter(m, sigma=sigma) for m in amap], axis=0
        ).astype(np.float32)
    raise ValueError(f"Expected 2D or 3D anomaly map, got shape {amap.shape}")


class BaseAnomalyDetector(ABC):
    """Abstract base class for unsupervised industrial anomaly detectors."""

    model_name: str = "base"

    def __init__(self, image_size: int = 128, sigma: float = 2.0) -> None:
        self.image_size = image_size
        self.sigma = sigma
        self.threshold: float = 0.5
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.map_mean: float = 0.0
        self.map_std: float = 1.0

    @abstractmethod
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        """Train/fit detector exclusively on defect-free (good) images."""

    @abstractmethod
    def predict_batch(self, images: torch.Tensor) -> AnomalyBatchOutput:
        """Compute image-level anomaly scores and pixel-level anomaly maps."""

    def calibrate(self, val_loader: DataLoader, quantile: float = 0.99) -> float:
        """Calibrate score normalization stats and decision threshold on normal validation samples."""
        scores: list[np.ndarray] = []
        maps: list[np.ndarray] = []
        for batch in val_loader:
            out = self.predict_batch(batch["image"])
            scores.append(out.image_scores)
            maps.append(out.anomaly_maps)

        all_scores = np.concatenate(scores, axis=0)
        all_maps = np.concatenate(maps, axis=0)
        self.score_mean = float(np.mean(all_scores))
        self.score_std = float(max(np.std(all_scores), 1e-6))
        self.map_mean = float(np.mean(all_maps))
        self.map_std = float(max(np.std(all_maps), 1e-6))

        # Unsupervised threshold: robust upper bound on good validation samples
        q_thresh = float(np.quantile(all_scores, quantile))
        sigma_thresh = self.score_mean + 2.5 * self.score_std
        self.threshold = float(max(q_thresh, sigma_thresh))
        return self.threshold

    def save(self, path: str | Path) -> Path:
        """Persist trained model state to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target)
        return target

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return serializable state dictionary."""

    @classmethod
    @abstractmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: str | torch.device = "cpu"
    ) -> "BaseAnomalyDetector":
        """Reconstruct detector from serialized state dictionary."""

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "BaseAnomalyDetector":
        """Load detector checkpoint from disk."""
        state = torch.load(Path(path), map_location=device, weights_only=False)
        return cls.from_state_dict(state, device=device)
