"""PaDiM-style Patch Distribution Modeling with per-patch Mahalanobis distance."""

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


class PaDiMAnomalyDetector(BaseAnomalyDetector):
    """Models per-patch multivariate Gaussian feature distributions on normal parts."""

    model_name = "padim"

    def __init__(
        self,
        image_size: int = 128,
        backbone_name: str = "multiscale_cnn",
        reduced_dim: int = 48,
        regularization: float = 0.01,
        pretrain_epochs: int = 10,
        sigma: float = 2.0,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(image_size=image_size, sigma=sigma)
        self.backbone_name = backbone_name
        self.reduced_dim = reduced_dim
        self.regularization = regularization
        self.pretrain_epochs = pretrain_epochs
        self.seed = seed
        self.device = torch.device(device)

        self.backbone = BackboneWrapper(backbone_name=backbone_name)
        self.selected_indices: np.ndarray | None = None
        self.mean_map: np.ndarray | None = None  # [HW, D]
        self.inv_cov_map: np.ndarray | None = None  # [HW, D, D]
        self.feat_hw: tuple[int, int] = (32, 32)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        self.backbone.to(self.device)
        pretrain_losses = self.backbone.maybe_pretrain(
            train_loader, device=self.device, epochs=self.pretrain_epochs
        )

        feats_list: list[np.ndarray] = []
        with torch.no_grad():
            for batch in train_loader:
                imgs = batch["image"].to(self.device)
                fmap = self.backbone.extract(imgs)  # [B, C, Hf, Wf]
                feats_list.append(fmap.cpu().numpy())

        feats = np.concatenate(feats_list, axis=0)  # [N, C, Hf, Wf]
        n_samples, c_dim, hf, wf = feats.shape
        self.feat_hw = (hf, wf)

        rng = np.random.default_rng(self.seed)
        d_dim = min(self.reduced_dim, c_dim)
        self.selected_indices = np.sort(rng.choice(c_dim, size=d_dim, replace=False))
        feats = feats[:, self.selected_indices, :, :]  # [N, D, Hf, Wf]

        # Reshape to [N, Hf*Wf, D]
        hw = hf * wf
        emb = feats.reshape(n_samples, d_dim, hw).transpose(2, 0, 1)  # [HW, N, D]

        mean = emb.mean(axis=1)  # [HW, D]
        eye = np.eye(d_dim, dtype=np.float32) * self.regularization
        inv_cov = np.zeros((hw, d_dim, d_dim), dtype=np.float32)

        for idx in range(hw):
            centered = emb[idx] - mean[idx]  # [N, D]
            cov = (centered.T @ centered) / max(1, n_samples - 1)
            cov_reg = cov.astype(np.float32) + eye
            inv_cov[idx] = np.linalg.inv(cov_reg).astype(np.float32)

        self.mean_map = mean.astype(np.float32)
        self.inv_cov_map = inv_cov

        if val_loader is not None:
            self.calibrate(val_loader)
        return {
            "num_patches": hw,
            "feature_dim": d_dim,
            "pretrain_loss_final": pretrain_losses[-1] if pretrain_losses else 0.0,
        }

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> AnomalyBatchOutput:
        if self.mean_map is None or self.inv_cov_map is None or self.selected_indices is None:
            raise RuntimeError("PaDiMAnomalyDetector must be fit before calling predict_batch.")

        x = images.to(self.device)
        fmap = self.backbone.extract(x).cpu().numpy()  # [B, C, Hf, Wf]
        fmap = fmap[:, self.selected_indices, :, :]
        bsz, d_dim, hf, wf = fmap.shape
        hw = hf * wf

        patches = fmap.reshape(bsz, d_dim, hw).transpose(2, 0, 1)  # [HW, B, D]
        diff = patches - self.mean_map[:, None, :]  # [HW, B, D]
        # Batched Mahalanobis: sum_ij diff[p, b, i] * inv_cov[p, i, j] * diff[p, b, j]
        left = np.einsum("pbd,pdk->pbk", diff, self.inv_cov_map)
        dist_sq = np.maximum(np.sum(left * diff, axis=-1), 0.0)  # [HW, B]
        dist = np.sqrt(dist_sq).T.reshape(bsz, hf, wf)  # [B, Hf, Wf]

        dist_tensor = torch.from_numpy(dist).unsqueeze(1).float()
        upsampled = F.interpolate(
            dist_tensor,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).numpy()

        smoothed = smooth_anomaly_map(upsampled, sigma=self.sigma)
        image_scores = smoothed.reshape(bsz, -1).max(axis=1).astype(np.float32)

        return AnomalyBatchOutput(image_scores=image_scores, anomaly_maps=smoothed)

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "image_size": self.image_size,
            "backbone_name": self.backbone_name,
            "reduced_dim": self.reduced_dim,
            "regularization": self.regularization,
            "pretrain_epochs": self.pretrain_epochs,
            "sigma": self.sigma,
            "seed": self.seed,
            "threshold": self.threshold,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "map_mean": self.map_mean,
            "map_std": self.map_std,
            "selected_indices": self.selected_indices,
            "mean_map": self.mean_map,
            "inv_cov_map": self.inv_cov_map,
            "feat_hw": self.feat_hw,
            "backbone_state": self.backbone.state_dict(),
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: str | torch.device = "cpu"
    ) -> "PaDiMAnomalyDetector":
        det = cls(
            image_size=state["image_size"],
            backbone_name=state["backbone_name"],
            reduced_dim=state["reduced_dim"],
            regularization=state["regularization"],
            pretrain_epochs=state["pretrain_epochs"],
            sigma=state["sigma"],
            seed=state["seed"],
            device=device,
        )
        det.backbone.load_state_dict(state["backbone_state"])
        det.backbone.to(det.device)
        det.selected_indices = state["selected_indices"]
        det.mean_map = state["mean_map"]
        det.inv_cov_map = state["inv_cov_map"]
        det.feat_hw = tuple(state["feat_hw"])
        det.threshold = float(state["threshold"])
        det.score_mean = float(state["score_mean"])
        det.score_std = float(state["score_std"])
        det.map_mean = float(state["map_mean"])
        det.map_std = float(state["map_std"])
        return det
