"""Convolutional Autoencoder with L1 + Structural Similarity (SSIM) loss."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vehicle_defect_ad.models.base import (
    AnomalyBatchOutput,
    BaseAnomalyDetector,
    smooth_anomaly_map,
)


def ssim_map(
    x: torch.Tensor, y: torch.Tensor, window_size: int = 7, c1: float = 0.01**2, c2: float = 0.03**2
) -> torch.Tensor:
    """Compute per-pixel SSIM map in [0, 1] for normalized images."""
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y_sq
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim = num / (den + 1e-8)
    return ssim.clamp(-1.0, 1.0)


class _ConvAutoencoderNet(nn.Module):
    """Symmetric strided encoder-decoder network."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, latent_dim, 4, stride=2, padding=1),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class ConvAEAnomalyDetector(BaseAnomalyDetector):
    """Convolutional Autoencoder trained with L1 + MS-SSIM reconstruction objective."""

    model_name = "convae"

    def __init__(
        self,
        image_size: int = 128,
        latent_dim: int = 64,
        epochs: int = 25,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        ssim_weight: float = 0.5,
        sigma: float = 2.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(image_size=image_size, sigma=sigma)
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.ssim_weight = ssim_weight
        self.device = torch.device(device)
        self.net = _ConvAutoencoderNet(latent_dim=latent_dim).to(self.device)
        self.history: list[float] = []

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        self.net.to(self.device)
        self.net.train()
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs)
        )
        self.history = []

        for _ in range(self.epochs):
            running = 0.0
            n_items = 0
            for batch in train_loader:
                imgs = batch["image"].to(self.device)
                recon = self.net(imgs)
                l1 = F.l1_loss(recon, imgs)
                ssim_loss = (1.0 - ssim_map(imgs, recon)).mean() * 0.5
                loss = (1.0 - self.ssim_weight) * l1 + self.ssim_weight * ssim_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * imgs.size(0)
                n_items += imgs.size(0)
            scheduler.step()
            self.history.append(running / max(n_items, 1))

        self.net.eval()
        if val_loader is not None:
            self.calibrate(val_loader)
        return {"train_loss_final": self.history[-1] if self.history else 0.0}

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> AnomalyBatchOutput:
        self.net.eval()
        x = images.to(self.device)
        recon = self.net(x)

        l1_map = torch.abs(x - recon).mean(dim=1)  # [B, H, W]
        ssim_err = (1.0 - ssim_map(x, recon)).mean(dim=1) * 0.5  # [B, H, W]
        raw_map = ((1.0 - self.ssim_weight) * l1_map + self.ssim_weight * ssim_err).cpu().numpy()
        smoothed = smooth_anomaly_map(raw_map, sigma=self.sigma)

        # Top-k% pixel average captures localized defects without drowning in background
        flat = smoothed.reshape(smoothed.shape[0], -1)
        k = max(1, int(flat.shape[1] * 0.02))
        top_k = np.partition(flat, -k, axis=1)[:, -k:]
        image_scores = top_k.mean(axis=1).astype(np.float32)

        return AnomalyBatchOutput(
            image_scores=image_scores,
            anomaly_maps=smoothed,
            reconstructions=recon.cpu().numpy(),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "image_size": self.image_size,
            "latent_dim": self.latent_dim,
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "ssim_weight": self.ssim_weight,
            "sigma": self.sigma,
            "threshold": self.threshold,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "map_mean": self.map_mean,
            "map_std": self.map_std,
            "history": self.history,
            "net_state": self.net.state_dict(),
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: str | torch.device = "cpu"
    ) -> "ConvAEAnomalyDetector":
        det = cls(
            image_size=state["image_size"],
            latent_dim=state["latent_dim"],
            epochs=state["epochs"],
            lr=state["lr"],
            weight_decay=state["weight_decay"],
            ssim_weight=state["ssim_weight"],
            sigma=state["sigma"],
            device=device,
        )
        det.net.load_state_dict(state["net_state"])
        det.threshold = float(state["threshold"])
        det.score_mean = float(state["score_mean"])
        det.score_std = float(state["score_std"])
        det.map_mean = float(state["map_mean"])
        det.map_std = float(state["map_std"])
        det.history = list(state.get("history", []))
        return det
