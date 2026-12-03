"""Evaluate trained anomaly detectors and generate benchmark reports and figures.

Usage:
    PYTHONPATH=src python3 scripts/evaluate.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vehicle_defect_ad.config import load_config
from vehicle_defect_ad.data import build_dataloaders, denormalize_tensor
from vehicle_defect_ad.evaluation import evaluate_predictions
from vehicle_defect_ad.models import load_detector
from vehicle_defect_ad.utils import set_seed
from vehicle_defect_ad.utils.visualization import (
    save_benchmark_summary_chart,
    save_qualitative_grid,
    save_roc_pr_curves,
)


def run_evaluation(
    config_path: Path,
    categories_override: list[str] | None = None,
    models_override: list[str] | None = None,
) -> list[dict]:
    cfg = load_config(config_path)
    set_seed(cfg.project.seed)
    device = cfg.resolve_device()

    categories = categories_override or cfg.data.categories
    models = models_override or cfg.evaluation.benchmark_models

    ckpt_dir = Path(cfg.artifacts.checkpoints_dir)
    reports_dir = Path(cfg.artifacts.reports_dir)
    figures_dir = Path(cfg.artifacts.figures_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []

    for category in categories:
        _, _, test_loader = build_dataloaders(
            root_dir=cfg.data.root_dir,
            category=category,
            image_size=cfg.data.image_size,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            val_split=cfg.data.val_split,
            seed=cfg.project.seed,
        )

        curves_data: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}

        for model_name in models:
            ckpt_path = ckpt_dir / f"{category}_{model_name}.pt"
            if not ckpt_path.exists():
                print(f"[SKIP] Missing checkpoint: {ckpt_path}")
                continue

            detector = load_detector(ckpt_path, device=device)

            all_images_rgb: list[np.ndarray] = []
            all_labels: list[int] = []
            all_scores: list[float] = []
            all_masks: list[np.ndarray] = []
            all_maps: list[np.ndarray] = []
            all_defect_types: list[str] = []

            t0 = time.perf_counter()
            for batch in test_loader:
                out = detector.predict_batch(batch["image"])
                for idx in range(batch["image"].shape[0]):
                    all_images_rgb.append(denormalize_tensor(batch["image"][idx]))
                all_labels.extend(batch["label"].numpy().tolist())
                all_scores.extend(out.image_scores.tolist())
                all_masks.append(batch["mask"].squeeze(1).numpy())
                all_maps.append(out.anomaly_maps)
                all_defect_types.extend(list(batch["defect_type"]))
            infer_ms = ((time.perf_counter() - t0) / max(1, len(all_labels))) * 1000.0

            y_img = np.asarray(all_labels, dtype=np.int64)
            s_img = np.asarray(all_scores, dtype=np.float32)
            gt_masks = np.concatenate(all_masks, axis=0)
            amaps = np.concatenate(all_maps, axis=0)

            metrics = evaluate_predictions(
                image_labels=y_img,
                image_scores=s_img,
                gt_masks=gt_masks,
                anomaly_maps=amaps,
                defect_types=all_defect_types,
                calibrated_threshold=detector.threshold,
                pro_fpr_limit=cfg.evaluation.pro_fpr_limit,
                num_thresholds=cfg.evaluation.num_thresholds,
            )
            record = {
                "category": category,
                "model": model_name,
                "num_test": len(all_labels),
                "latency_ms_per_image": round(infer_ms, 2),
                **metrics,
            }
            all_records.append(record)
            curves_data[model_name] = (
                y_img,
                s_img,
                metrics["image_auroc"],
                metrics["image_ap"],
            )

            print(
                f"[EVAL] {category:10s} | {model_name:10s} | "
                f"Img-AUC={metrics['image_auroc']:.4f} | "
                f"Pix-AUC={metrics['pixel_auroc']:.4f} | "
                f"PRO={metrics['pro_score']:.4f} | "
                f"Opt-F1={metrics['image_opt_f1']:.4f} | "
                f"Latency={infer_ms:.1f}ms"
            )

            if model_name == cfg.model.name or model_name == "hybrid":
                # Pick 1 good + up to 4 diverse defect types for qualitative grid
                picked_indices: list[int] = []
                seen_types: set[str] = set()
                for idx, dtype in enumerate(all_defect_types):
                    if dtype == "good" and "good" not in seen_types:
                        picked_indices.append(idx)
                        seen_types.add(dtype)
                        break
                for idx, dtype in enumerate(all_defect_types):
                    if dtype != "good" and dtype not in seen_types:
                        picked_indices.append(idx)
                        seen_types.add(dtype)
                    if len(picked_indices) >= 5:
                        break

                qual_samples = [
                    {
                        "image_rgb": all_images_rgb[i],
                        "gt_mask": gt_masks[i],
                        "anomaly_map": amaps[i],
                        "defect_type": all_defect_types[i],
                        "score": float(s_img[i]),
                    }
                    for i in picked_indices
                ]
                pix_thresh = detector.map_mean + 2.5 * max(detector.map_std, 1e-4)
                save_qualitative_grid(
                    qual_samples,
                    category=category,
                    model_name=model_name,
                    out_path=figures_dir / f"{category}_{model_name}_qualitative.png",
                    pixel_threshold=pix_thresh,
                )

        if curves_data:
            save_roc_pr_curves(
                curves_data,
                category=category,
                out_path=figures_dir / f"{category}_roc_pr.png",
            )

    if all_records:
        save_benchmark_summary_chart(
            all_records, out_path=figures_dir / "benchmark_summary.png"
        )
        json_path = reports_dir / "benchmark_metrics.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2)

        flat_rows = [
            {k: v for k, v in r.items() if k not in ("confusion_matrix", "per_defect")}
            for r in all_records
        ]
        csv_path = reports_dir / "benchmark_metrics.csv"
        pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
        print(f"Saved benchmark reports -> {json_path} & {csv_path}")

    return all_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained vehicle defect detectors.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    run_evaluation(
        config_path=args.config,
        categories_override=args.categories,
        models_override=args.models,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
