"""PatchCore-style Coreset Memory Bank anomaly detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vehicle_defect_ad.models.backbone import BackboneWrapper
from vehicle_defect_ad.models.base import (
    AnomalyBatchOutput,
    BaseAnomalyDetector,
    smooth_anomaly_map,
)


def greedy_coreset_subsample(
    embeddings: np.ndarray, ratio: float = 0.2, seed: int = 42, proj_dim: int = 64
) -> np.ndarray:
    """Select representative coreset patch embeddings via k-center greedy algorithm."""
    n = embeddings.shape[0]
    target_n = max(16, min(n, int(round(n * ratio))))
    if target_n >= n:
        return embeddings.astype(np.float32)

    rng = np.random.default_rng(seed)
    # Random orthogonal-style projection speeds up distance computations for large dims
    if embeddings.shape[1] > proj_dim:
        proj = rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(embeddings.shape[1], proj_dim))
        pts = (embeddings @ proj).astype(np.float32)
    else:
        pts = embeddings.astype(np.float32)

    first_idx = int(rng.integers(0, n))
    selected = [first_idx]
    min_dists = np.linalg.norm(pts - pts[first_idx], axis=1)

    for _ in range(1, target_n):
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        d = np.linalg.norm(pts - pts[next_idx], axis=1)
        min_dists = np.minimum(min_dists, d)

    return embeddings[selected].astype(np.float32)


class PatchCoreAnomalyDetector(BaseAnomalyDetector):
    """Locally-aware multi-scale patch memory bank with greedy coreset subsampling."""

    model_name = "patchcore"

    def __init__(
        self,
        image_size: int = 128,
        backbone_name: str = "multiscale_cnn",
        coreset_ratio: float = 0.20,
        num_neighbors: int = 3,
        patch_size: int = 3,
        pretrain_epochs: int = 10,
        sigma: float = 2.0,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(image_size=image_size, sigma=sigma)
        self.backbone_name = backbone_name
        self.coreset_ratio = coreset_ratio
        self.num_neighbors = num_neighbors
        self.patch_size = patch_size
        self.pretrain_epochs = pretrain_epochs
        self.seed = seed
        self.device = torch.device(device)

        self.backbone = BackboneWrapper(backbone_name=backbone_name)
        self.memory_bank: np.ndarray | None = None  # [M, C]

    def _extract_local_patches(self, images: torch.Tensor) -> tuple[np.ndarray, int, int]:
        """Extract locally aggregated patch vectors [B, Hf*Wf, C]."""
        with torch.no_grad():
            x = images.to(self.device)
            fmap = self.backbone.extract(x)  # [B, C, Hf, Wf]
            if self.patch_size > 1:
                pad = self.patch_size // 2
                fmap = F.avg_pool2d(fmap, kernel_size=self.patch_size, stride=1, padding=pad)
            bsz, ch, hf, wf = fmap.shape
            patches = fmap.permute(0, 2, 3, 1).reshape(bsz, hf * wf, ch).cpu().numpy()
        return patches.astype(np.float32), hf, wf

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        self.backbone.to(self.device)
        pretrain_losses = self.backbone.maybe_pretrain(
            train_loader, device=self.device, epochs=self.pretrain_epochs
        )

        all_patches: list[np.ndarray] = []
        for batch in train_loader:
            patches, _, _ = self._extract_local_patches(batch["image"])
            all_patches.append(patches.reshape(-1, patches.shape[-1]))

        stacked = np.concatenate(all_patches, axis=0)
        self.memory_bank = greedy_coreset_subsample(
            stacked, ratio=self.coreset_ratio, seed=self.seed
        )

        if val_loader is not None:
            self.calibrate(val_loader)
        return {
            "total_train_patches": int(stacked.shape[0]),
            "coreset_patches": int(self.memory_bank.shape[0]),
            "pretrain_loss_final": pretrain_losses[-1] if pretrain_losses else 0.0,
        }

    def predict_batch(self, images: torch.Tensor) -> AnomalyBatchOutput:
        if self.memory_bank is None:
            raise RuntimeError("PatchCoreAnomalyDetector must be fit before calling predict_batch.")

        patches, hf, wf = self._extract_local_patches(images)  # [B, HW, C]
        bsz, hw, ch = patches.shape
        flat = patches.reshape(bsz * hw, ch)

        # Compute squared Euclidean distance to coreset memory bank via PyTorch on device
        flat_t = torch.from_numpy(flat).to(self.device)
        bank_t = torch.from_numpy(self.memory_bank).to(self.device)
        dists = torch.cdist(flat_t, bank_t, p=2)  # [B*HW, M]
        k = min(self.num_neighbors, bank_t.shape[0])
        knn_dists, _ = torch.topk(dists, k=k, dim=1, largest=False)

        # Nearest-neighbor distance + softmax re-weighting across neighbors (PatchCore scoring)
        nn_dist = knn_dists[:, 0]
        if k > 1:
            weights = torch.softmax(knn_dists, dim=1)
            patch_scores = (1.0 - weights[:, 0] * 0.25) * nn_dist
        else:
            patch_scores = nn_dist

        score_grid = patch_scores.reshape(bsz, 1, hf, wf)
        upsampled = F.interpolate(
            score_grid,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).cpu().numpy()

        smoothed = smooth_anomaly_map(upsampled, sigma=self.sigma)
        image_scores = smoothed.reshape(bsz, -1).max(axis=1).astype(np.float32)

        return AnomalyBatchOutput(image_scores=image_scores, anomaly_maps=smoothed)

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "image_size": self.image_size,
            "backbone_name": self.backbone_name,
            "coreset_ratio": self.coreset_ratio,
            "num_neighbors": self.num_neighbors,
            "patch_size": self.patch_size,
            "pretrain_epochs": self.pretrain_epochs,
            "sigma": self.sigma,
            "seed": self.seed,
            "threshold": self.threshold,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "map_mean": self.map_mean,
            "map_std": self.map_std,
            "memory_bank": self.memory_bank,
            "backbone_state": self.backbone.state_dict(),
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: str | torch.device = "cpu"
    ) -> "PatchCoreAnomalyDetector":
        det = cls(
            image_size=state["image_size"],
            backbone_name=state["backbone_name"],
            coreset_ratio=state["coreset_ratio"],
            num_neighbors=state["num_neighbors"],
            patch_size=state["patch_size"],
            pretrain_epochs=state["pretrain_epochs"],
            sigma=state["sigma"],
            seed=state["seed"],
            device=device,
        )
        det.backbone.load_state_dict(state["backbone_state"])
        det.backbone.to(det.device)
        det.memory_bank = state["memory_bank"]
        det.threshold = float(state["threshold"])
        det.score_mean = float(state["score_mean"])
        det.score_std = float(state["score_std"])
        det.map_mean = float(state["map_mean"])
        det.map_std = float(state["map_std"])
        return det
