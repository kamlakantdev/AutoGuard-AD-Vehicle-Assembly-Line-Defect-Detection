"""Official MVTec AD dataset downloader and structure verifier.

Usage:
    PYTHONPATH=src python3 scripts/download_mvtec.py --categories cable screw metal_nut
    PYTHONPATH=src python3 scripts/download_mvtec.py --verify-only --output-dir data/mvtec_ad
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

from vehicle_defect_ad.data import MVTEC_CATEGORIES, summarize_category

MVTEC_BASE_URLS = {
    "cable": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937413-1629951498/cable.tar.xz",
    "screw": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938130-1629953152/screw.tar.xz",
    "metal_nut": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937637-1629952063/metal_nut.tar.xz",
    "transistor": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938166-1629953277/transistor.tar.xz",
    "bottle": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937370-1629951468/bottle.tar.xz",
}


def download_category(category: str, output_dir: Path) -> None:
    if category not in MVTEC_BASE_URLS:
        raise ValueError(
            f"Direct archive URL not configured for '{category}'. "
            f"Supported direct downloads: {list(MVTEC_BASE_URLS.keys())}. "
            "Alternatively, manually extract MVTec AD from https://www.mvtec.com/company/research/datasets/mvtec-ad."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{category}.tar.xz"
    url = MVTEC_BASE_URLS[category]
    print(f"Downloading {category} from {url} -> {archive_path} ...")
    urlretrieve(url, archive_path)
    print(f"Extracting {archive_path} ...")
    with tarfile.open(archive_path, "r:xz") as tar:
        tar.extractall(path=output_dir)
    archive_path.unlink(missing_ok=True)
    print(f"Ready: {output_dir / category}")


def verify_dataset(output_dir: Path, categories: list[str]) -> bool:
    ok = True
    for cat in categories:
        if cat not in MVTEC_CATEGORIES:
            print(f"[WARN] Unknown MVTec category: {cat}")
        try:
            summary = summarize_category(output_dir, cat)
            print(
                f"[OK] {cat:10s} | train_good={summary['train_good']:3d} | "
                f"test_good={summary['test_good']:2d} | "
                f"test_defect={summary['test_defect']:2d} | "
                f"types={summary['defect_types']}"
            )
        except Exception as exc:
            print(f"[MISSING] {cat}: {exc}")
            ok = False
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Download or verify MVTec AD dataset.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/mvtec_ad"), help="Dataset root directory."
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["cable", "screw", "metal_nut"],
        help="Categories to download/verify.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing MVTec AD directory without downloading.",
    )
    args = parser.parse_args()

    if not args.verify_only:
        for cat in args.categories:
            if (args.output_dir / cat).exists():
                print(f"Category '{cat}' already exists at {args.output_dir / cat}; skipping download.")
                continue
            try:
                download_category(cat, args.output_dir)
            except Exception as exc:
                print(f"[ERROR] Failed to download '{cat}': {exc}", file=sys.stderr)
                print(
                    "Tip: For offline/sandbox environments, generate MVTec-compatible synthetic "
                    "industrial samples with:\n"
                    "  PYTHONPATH=src python3 scripts/generate_sample_data.py",
                    file=sys.stderr,
                )
                return 1

    all_ok = verify_dataset(args.output_dir, args.categories)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
