"""Typed configuration management for Vehicle Defect AD."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass
class ProjectConfig:
    name: str = "AutoGuard-AD: Vehicle Assembly Line Defect Detection"
    seed: int = 42
    device: str = "auto"


@dataclass
class DataConfig:
    root_dir: str = "data/mvtec_ad"
    categories: list[str] = field(default_factory=lambda: ["cable", "screw", "metal_nut"])
    image_size: int = 128
    batch_size: int = 16
    num_workers: int = 0
    val_split: float = 0.15


@dataclass
class ModelConfig:
    name: str = "hybrid"
    backbone: str = "multiscale_cnn"
    feature_dim: int = 96
    latent_dim: int = 64
    epochs: int = 25
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    ssim_weight: float = 0.5
    padim_reduced_dim: int = 48
    padim_regularization: float = 0.01
    patchcore_coreset_ratio: float = 0.20
    patchcore_num_neighbors: int = 3
    patchcore_patch_size: int = 3
    hybrid_weights: dict[str, float] = field(
        default_factory=lambda: {"convae": 0.35, "padim": 0.30, "patchcore": 0.35}
    )
    anomaly_map_sigma: float = 2.0


@dataclass
class EvaluationConfig:
    benchmark_models: list[str] = field(
        default_factory=lambda: ["convae", "padim", "patchcore", "hybrid"]
    )
    pro_fpr_limit: float = 0.30
    num_thresholds: int = 100


@dataclass
class ArtifactsConfig:
    checkpoints_dir: str = "artifacts/checkpoints"
    reports_dir: str = "artifacts/reports"
    figures_dir: str = "artifacts/figures"
    predictions_dir: str = "artifacts/predictions"


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)

    def resolve_device(self) -> torch.device:
        """Resolve compute device from config string."""
        requested = self.project.device.lower()
        if requested == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(requested)


def _merge_dataclass(dc_cls: type, raw: dict[str, Any] | None) -> Any:
    raw = raw or {}
    valid = {f.name for f in dc_cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in valid}
    return dc_cls(**filtered)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration into typed AppConfig."""
    if path is None:
        return AppConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        project=_merge_dataclass(ProjectConfig, raw.get("project")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
        artifacts=_merge_dataclass(ArtifactsConfig, raw.get("artifacts")),
    )
