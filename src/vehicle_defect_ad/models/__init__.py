"""Model factory and registry for anomaly detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from vehicle_defect_ad.config import AppConfig
from vehicle_defect_ad.models.base import AnomalyBatchOutput, BaseAnomalyDetector
from vehicle_defect_ad.models.convae import ConvAEAnomalyDetector
from vehicle_defect_ad.models.hybrid import HybridAnomalyDetector
from vehicle_defect_ad.models.padim import PaDiMAnomalyDetector
from vehicle_defect_ad.models.patchcore import PatchCoreAnomalyDetector

MODEL_REGISTRY: dict[str, type[BaseAnomalyDetector]] = {
    "convae": ConvAEAnomalyDetector,
    "padim": PaDiMAnomalyDetector,
    "patchcore": PatchCoreAnomalyDetector,
    "hybrid": HybridAnomalyDetector,
}


def build_detector(
    model_name: str, cfg: AppConfig, device: str | torch.device | None = None
) -> BaseAnomalyDetector:
    """Instantiate an anomaly detector from AppConfig."""
    name = model_name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY)}")

    dev = torch.device(device) if device is not None else cfg.resolve_device()
    m = cfg.model
    d = cfg.data

    if name == "convae":
        return ConvAEAnomalyDetector(
            image_size=d.image_size,
            latent_dim=m.latent_dim,
            epochs=m.epochs,
            lr=m.lr,
            weight_decay=m.weight_decay,
            ssim_weight=m.ssim_weight,
            sigma=m.anomaly_map_sigma,
            device=dev,
        )
    if name == "padim":
        return PaDiMAnomalyDetector(
            image_size=d.image_size,
            backbone_name=m.backbone,
            reduced_dim=m.padim_reduced_dim,
            regularization=m.padim_regularization,
            pretrain_epochs=max(5, m.epochs // 3),
            sigma=m.anomaly_map_sigma,
            seed=cfg.project.seed,
            device=dev,
        )
    if name == "patchcore":
        return PatchCoreAnomalyDetector(
            image_size=d.image_size,
            backbone_name=m.backbone,
            coreset_ratio=m.patchcore_coreset_ratio,
            num_neighbors=m.patchcore_num_neighbors,
            patch_size=m.patchcore_patch_size,
            pretrain_epochs=max(5, m.epochs // 3),
            sigma=m.anomaly_map_sigma,
            seed=cfg.project.seed,
            device=dev,
        )
    return HybridAnomalyDetector(
        image_size=d.image_size,
        weights=m.hybrid_weights,
        convae_kwargs={
            "latent_dim": m.latent_dim,
            "epochs": m.epochs,
            "lr": m.lr,
            "weight_decay": m.weight_decay,
            "ssim_weight": m.ssim_weight,
        },
        padim_kwargs={
            "backbone_name": m.backbone,
            "reduced_dim": m.padim_reduced_dim,
            "regularization": m.padim_regularization,
            "pretrain_epochs": max(5, m.epochs // 3),
            "seed": cfg.project.seed,
        },
        patchcore_kwargs={
            "backbone_name": m.backbone,
            "coreset_ratio": m.patchcore_coreset_ratio,
            "num_neighbors": m.patchcore_num_neighbors,
            "patch_size": m.patchcore_patch_size,
            "pretrain_epochs": max(5, m.epochs // 3),
            "seed": cfg.project.seed,
        },
        sigma=m.anomaly_map_sigma,
        device=dev,
    )


def load_detector(
    path: str | Path, device: str | torch.device = "cpu"
) -> BaseAnomalyDetector:
    """Load any saved detector checkpoint automatically by inspecting model_name."""
    state: dict[str, Any] = torch.load(Path(path), map_location=device, weights_only=False)
    name = state["model_name"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Checkpoint specifies unknown model '{name}'")
    return MODEL_REGISTRY[name].from_state_dict(state, device=device)


__all__ = [
    "AnomalyBatchOutput",
    "BaseAnomalyDetector",
    "ConvAEAnomalyDetector",
    "PaDiMAnomalyDetector",
    "PatchCoreAnomalyDetector",
    "HybridAnomalyDetector",
    "MODEL_REGISTRY",
    "build_detector",
    "load_detector",
]
