"""Train unsupervised anomaly detection models on MVTec AD categories.

Usage:
    PYTHONPATH=src python3 scripts/train.py --config configs/default.yaml
    PYTHONPATH=src python3 scripts/train.py --categories cable screw --models convae padim patchcore hybrid
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vehicle_defect_ad.config import load_config
from vehicle_defect_ad.data import build_dataloaders
from vehicle_defect_ad.models import MODEL_REGISTRY, build_detector
from vehicle_defect_ad.utils import set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train vehicle assembly anomaly detectors.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.project.seed)
    device = cfg.resolve_device()

    categories = args.categories or cfg.data.categories
    models = args.models or cfg.evaluation.benchmark_models
    if args.epochs is not None:
        cfg.model.epochs = args.epochs

    ckpt_dir = Path(cfg.artifacts.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(cfg.artifacts.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_log: list[dict] = []
    print(f"Device: {device} | Categories: {categories} | Models: {models}")

    for category in categories:
        train_loader, val_loader, _ = build_dataloaders(
            root_dir=cfg.data.root_dir,
            category=category,
            image_size=cfg.data.image_size,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            val_split=cfg.data.val_split,
            seed=cfg.project.seed,
        )
        for model_name in models:
            if model_name not in MODEL_REGISTRY:
                raise ValueError(f"Unsupported model '{model_name}'")
            t0 = time.perf_counter()
            detector = build_detector(model_name, cfg, device=device)
            fit_stats = detector.fit(train_loader, val_loader)
            elapsed = time.perf_counter() - t0

            ckpt_path = ckpt_dir / f"{category}_{model_name}.pt"
            detector.save(ckpt_path)

            entry = {
                "category": category,
                "model": model_name,
                "train_seconds": round(elapsed, 2),
                "calibrated_threshold": round(detector.threshold, 4),
                "checkpoint": str(ckpt_path),
                "stats": fit_stats,
            }
            train_log.append(entry)
            print(
                f"[TRAINED] {category:10s} | {model_name:10s} | "
                f"time={elapsed:5.2f}s | thresh={detector.threshold:.4f} -> {ckpt_path}"
            )

    summary_path = reports_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(train_log, f, indent=2)
    print(f"Saved training summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
