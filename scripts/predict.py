"""Single-image or directory inference CLI with visual overlay export.

Usage:
    PYTHONPATH=src python3 scripts/predict.py --image data/mvtec_ad/cable/test/bent_wire/000.png --category cable
    PYTHONPATH=src python3 scripts/predict.py --category screw --model hybrid
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vehicle_defect_ad.config import load_config
from vehicle_defect_ad.inference import DefectInspectionPipeline
from vehicle_defect_ad.utils.visualization import save_inspection_panel


def main() -> int:
    parser = argparse.ArgumentParser(description="Run defect inspection on assembly line image(s).")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image or folder.")
    parser.add_argument("--category", type=str, required=True, help="Part category (cable, screw, metal_nut).")
    parser.add_argument("--model", type=str, default="hybrid", help="Model name.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = DefectInspectionPipeline(
        checkpoints_dir=cfg.artifacts.checkpoints_dir,
        device=cfg.resolve_device(),
    )
    out_dir = args.output_dir or Path(cfg.artifacts.predictions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image is None:
        test_root = Path(cfg.data.root_dir) / args.category / "test"
        candidates = sorted(test_root.rglob("*.png"))
        if not candidates:
            raise FileNotFoundError(f"No test images found under {test_root}")
        targets = [candidates[0], candidates[-1]] if len(candidates) > 1 else [candidates[0]]
    elif args.image.is_dir():
        targets = sorted(args.image.glob("*.png")) + sorted(args.image.glob("*.jpg"))
    else:
        targets = [args.image]

    for img_path in targets:
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        pred = pipeline.inspect_rgb(
            rgb,
            category=args.category,
            model_name=args.model,
            threshold_override=args.threshold,
        )
        res = {"image": str(img_path), **pred.to_dict()}

        panel_path = out_dir / f"{args.category}_{img_path.parent.name}_{img_path.stem}_inspection.png"
        title = (
            f"{args.category.upper()} | {res['status']} | "
            f"score={res['anomaly_score']:.3f} (thr={res['threshold']:.3f}) | "
            f"conf={res['confidence']:.1%}"
        )
        detector = pipeline.get_detector(args.category, args.model)
        pix_thresh = detector.map_mean + 2.5 * max(detector.map_std, 1e-4)
        norm_high = max(
            float(pred.anomaly_map.max()),
            detector.map_mean + 6.0 * max(detector.map_std, 1e-4),
        )
        save_inspection_panel(
            rgb,
            pred.anomaly_map,
            None,
            title=title,
            out_path=panel_path,
            pixel_threshold=pix_thresh,
            norm_low=max(0.0, detector.map_mean),
            norm_high=norm_high,
        )
        print(json.dumps(res))
        print(f"Saved inspection visual -> {panel_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
